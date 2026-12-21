//! Attribute filters: a filter expression (`{"kind": "note", "team": {"$gte": 2}}`) compiled against the
//! generation's attribute schema (`manifest.attrs`) into the `u32` words the scan kernels take
//! (`thread_core::filter`). The same expressions compile to the same words as in the TypeScript and Python SDKs
//! (`sdk/ts/test/fixtures/filters.json`).

use std::collections::HashSet;

use serde_json::Value;

use crate::error::{Error, Result};
use crate::json::JsonValue;

const OP_EQ: u32 = 0;
const OP_NE: u32 = 1;
const OP_IN: u32 = 2;
const OP_NIN: u32 = 3;
const OP_RANGE: u32 = 4;
const OP_BITS_ANY: u32 = 5;
const OP_BITS_ALL: u32 = 6;
const OP_BITS_NONE: u32 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldType {
    Number,
    Enum,
    Bool,
}

impl FieldType {
    /// The type's name in a schema: `number`, `enum` or `bool`.
    pub fn name(self) -> &'static str {
        match self {
            FieldType::Number => "number",
            FieldType::Enum => "enum",
            FieldType::Bool => "bool",
        }
    }
}

/// One field of an attribute schema: `bits` bits of the word from bit `offset`.
#[derive(Clone, Debug, PartialEq)]
pub struct AttrField {
    pub name: String,
    pub kind: FieldType,
    pub offset: u32,
    pub bits: u32,
    pub min: i64,
    pub values: Vec<String>,
}

/// A validated attribute schema.
#[derive(Clone, Debug, PartialEq)]
pub struct AttrSchema {
    pub fields: Vec<AttrField>,
}

fn u32mask(bits: u32) -> u64 {
    if bits >= 32 {
        0xffff_ffff
    } else {
        (1u64 << bits) - 1
    }
}

fn is_int(v: f64) -> bool {
    v.is_finite() && v.fract() == 0.0
}

impl AttrSchema {
    /// Parses and validates `manifest.attrs`.
    pub fn from_json(v: &Value) -> Result<AttrSchema> {
        let fields = v
            .get("fields")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::invalid("attrs: schema needs a fields array"))?;
        let mut out: Vec<AttrField> = Vec::with_capacity(fields.len());
        let mut used: u64 = 0;
        for f in fields {
            let name = f
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            if name.is_empty() || out.iter().any(|o| o.name == name) {
                return Err(Error::invalid(format!(
                    "attrs: bad or duplicate field name {name:?}"
                )));
            }
            let kind = match f.get("type").and_then(Value::as_str) {
                Some("number") => FieldType::Number,
                Some("enum") => FieldType::Enum,
                Some("bool") => FieldType::Bool,
                t => {
                    return Err(Error::invalid(format!(
                        "attrs: field {name}: unknown type {}",
                        t.unwrap_or("undefined")
                    )))
                }
            };
            let int = |k: &str| f.get(k).and_then(Value::as_f64).filter(|x| is_int(*x));
            let (Some(offset), Some(bits)) = (int("offset"), int("bits")) else {
                return Err(Error::invalid(format!(
                    "attrs: field {name}: bad offset/bits"
                )));
            };
            if offset < 0.0 || bits < 1.0 || offset + bits > 32.0 {
                return Err(Error::invalid(format!(
                    "attrs: field {name}: bad offset/bits"
                )));
            }
            let (offset, bits) = (offset as u32, bits as u32);
            if kind == FieldType::Bool && bits != 1 {
                return Err(Error::invalid(format!(
                    "attrs: field {name}: a bool is one bit"
                )));
            }
            let values: Vec<String> = f
                .get("values")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .map(|s| s.as_str().unwrap_or_default().to_string())
                        .collect()
                })
                .unwrap_or_default();
            if kind == FieldType::Enum
                && (f.get("values").and_then(Value::as_array).is_none()
                    || values.len() as u64 > u32mask(bits))
            {
                return Err(Error::invalid(format!(
                    "attrs: field {name}: enum values do not fit {bits} bits"
                )));
            }
            let m = (u32mask(bits) << offset) & 0xffff_ffff;
            if used & m != 0 {
                return Err(Error::invalid(format!(
                    "attrs: field {name} overlaps another field"
                )));
            }
            used |= m;
            let min = f.get("min").and_then(Value::as_f64).map_or(0, |x| x as i64);
            out.push(AttrField {
                name,
                kind,
                offset,
                bits,
                min,
                values,
            });
        }
        Ok(AttrSchema { fields: out })
    }
}

fn raw_field() -> AttrField {
    AttrField {
        name: "attrs".into(),
        kind: FieldType::Number,
        offset: 0,
        bits: 32,
        min: 0,
        values: Vec::new(),
    }
}

fn field_of(schema: Option<&AttrSchema>, name: &str) -> Result<AttrField> {
    if let Some(f) = schema.and_then(|s| s.fields.iter().find(|f| f.name == name)) {
        return Ok(f.clone());
    }
    if schema.is_none_or(|s| s.fields.is_empty()) && name == "attrs" {
        return Ok(raw_field());
    }
    Err(Error::invalid(match schema {
        Some(_) => format!("attrs: unknown field {name:?}"),
        None => {
            "attrs: this index has no attribute schema; the only field is \"attrs\"".to_string()
        }
    }))
}

/// A field value as stored: `null` when it is not a valid value of the field.
fn encode(f: &AttrField, v: &JsonValue) -> Option<u64> {
    match f.kind {
        FieldType::Bool => match v {
            JsonValue::Bool(true) => Some(1),
            JsonValue::Bool(false) => Some(0),
            JsonValue::Number(n) if *n == 1.0 => Some(1),
            JsonValue::Number(n) if *n == 0.0 => Some(0),
            _ => None,
        },
        FieldType::Enum => {
            let s = v.as_str()?;
            f.values.iter().position(|x| x == s).map(|i| i as u64 + 1)
        }
        FieldType::Number => {
            let n = v.as_f64().filter(|n| is_int(*n))?;
            let x = n - f.min as f64;
            (x >= 0.0 && x <= u32mask(f.bits) as f64).then_some(x as u64)
        }
    }
}

fn field_num(f: &JsonValue, k: &str) -> f64 {
    f.get(k).and_then(JsonValue::as_f64).unwrap_or(0.0)
}

/// A schema (`{fields: [...]}`) from a field spec map, as the TypeScript `defineAttrs` builds it: `"bool"` or
/// `{bool: true}` (one bit), `{values: [...]}` (an enum, value 0 is "none"), `{bits, min?}` (an integer). Fields are
/// packed from the lowest free bit. With `prev`, its fields keep their layout and new ones follow them; a field
/// named again must keep its layout (an enum may append values that fit its bits).
pub fn define_attrs(spec: &JsonValue, prev: Option<&JsonValue>) -> Result<JsonValue> {
    let mut fields: Vec<JsonValue> = prev
        .and_then(|p| p.get("fields"))
        .and_then(JsonValue::as_array)
        .map(<[JsonValue]>::to_vec)
        .unwrap_or_default();
    let mut offset = fields
        .iter()
        .map(|f| field_num(f, "offset") + field_num(f, "bits"))
        .fold(0.0, f64::max) as u32;
    let entries = spec
        .entries()
        .ok_or_else(|| Error::invalid("attrs: a field spec map must be an object"))?;
    for (name, s) in entries {
        let mut chars = name.chars();
        let ok = chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !ok {
            return Err(Error::invalid(format!(
                "attrs: bad field name {}",
                JsonValue::string(name).to_json()
            )));
        }
        let base = |t: &str, bits: u32| {
            JsonValue::object([
                ("name", JsonValue::string(name)),
                ("type", JsonValue::string(t)),
                ("offset", JsonValue::Number(offset as f64)),
                ("bits", JsonValue::Number(bits as f64)),
            ])
        };
        let is_bool = s.as_str() == Some("bool") || s.get("bool").is_some();
        let f = if is_bool {
            base("bool", 1)
        } else if let Some(values) = s.get("values") {
            let vs = values.as_array().unwrap_or(&[]);
            let distinct: HashSet<&str> = vs.iter().filter_map(JsonValue::as_str).collect();
            if vs.is_empty() || distinct.len() != vs.len() {
                return Err(Error::invalid(format!(
                    "attrs: field {name}: values must be distinct strings"
                )));
            }
            let mut bits = 0;
            while (1u64 << bits) < vs.len() as u64 + 1 {
                bits += 1;
            }
            let mut f = base("enum", bits.max(1));
            f.set("values", JsonValue::Array(vs.to_vec()));
            f
        } else if matches!(s, JsonValue::Object(_)) {
            let bits = s
                .get("bits")
                .and_then(JsonValue::as_f64)
                .unwrap_or(f64::NAN);
            if !is_int(bits) || !(1.0..=32.0).contains(&bits) {
                return Err(Error::invalid(format!(
                    "attrs: field {name}: bits must be 1..32"
                )));
            }
            let min = s.get("min").filter(|m| !matches!(m, JsonValue::Null));
            if let Some(m) = min {
                if !m.as_f64().is_some_and(is_int) {
                    return Err(Error::invalid(format!(
                        "attrs: field {name}: min must be an integer"
                    )));
                }
            }
            let mut f = base("number", bits as u32);
            if let Some(m) = min.filter(|m| m.as_f64() != Some(0.0)) {
                f.set("min", m.clone());
            }
            f
        } else {
            return Err(Error::invalid(format!("attrs: field {name}: bad spec")));
        };
        if let Some(at) = fields
            .iter()
            .position(|p| p.get("name").and_then(JsonValue::as_str) == Some(name))
        {
            // An existing field keeps its layout.
            let p = &fields[at];
            let pt = p.get("type").and_then(JsonValue::as_str).unwrap_or("");
            let ft = f.get("type").and_then(JsonValue::as_str).unwrap_or("");
            let same = pt == ft
                && (pt != "number"
                    || (field_num(p, "bits") == field_num(&f, "bits")
                        && field_num(p, "min") == field_num(&f, "min")));
            let pv = p.get("values").and_then(JsonValue::as_array).unwrap_or(&[]);
            let fv = f.get("values").and_then(JsonValue::as_array).unwrap_or(&[]);
            let enum_ok = pt != "enum"
                || (pv.iter().enumerate().all(|(i, v)| fv.get(i) == Some(v))
                    && fv.len() as u64 <= u32mask(field_num(p, "bits") as u32));
            if !same || !enum_ok {
                return Err(Error::invalid(format!(
                    "attrs: field {name} exists with another layout (a schema only adds fields, or enum values that fit the field's {} bits)",
                    field_num(p, "bits")
                )));
            }
            if let Some(v) = f.get("values") {
                let v = v.clone();
                fields[at].set("values", v);
            }
            continue;
        }
        offset += field_num(&f, "bits") as u32;
        fields.push(f);
    }
    if offset > 32 {
        return Err(Error::invalid(format!(
            "attrs: the fields need {offset} bits, the word has 32"
        )));
    }
    Ok(JsonValue::object([("fields", JsonValue::Array(fields))]))
}

/// Whether `next` keeps every field of `prev` as it is (an enum may append values): the rule for changing a schema.
pub fn schema_extends(prev: &JsonValue, next: &JsonValue) -> bool {
    let fields = |s: &JsonValue| {
        s.get("fields")
            .and_then(JsonValue::as_array)
            .map(<[JsonValue]>::to_vec)
            .unwrap_or_default()
    };
    let nf = fields(next);
    for p in fields(prev) {
        let name = p.get("name");
        let Some(n) = nf.iter().find(|f| f.get("name") == name) else {
            return false;
        };
        for k in ["type", "offset", "bits"] {
            if n.get(k) != p.get(k) {
                return false;
            }
        }
        if field_num(n, "min") != field_num(&p, "min") {
            return false;
        }
        if p.get("type").and_then(JsonValue::as_str) == Some("enum") {
            let pv = p.get("values").and_then(JsonValue::as_array).unwrap_or(&[]);
            let nv = n.get("values").and_then(JsonValue::as_array).unwrap_or(&[]);
            if pv.iter().enumerate().any(|(i, v)| nv.get(i) != Some(v)) {
                return false;
            }
        }
    }
    true
}

/// The attribute word of one document: a raw u32 (a number), or an object of field values under `schema`, as the
/// TypeScript `packAttrs` packs it (null values are skipped).
pub fn pack_attrs(schema: Option<&AttrSchema>, values: &JsonValue) -> Result<u32> {
    match values {
        JsonValue::Number(n) => {
            if !is_int(*n) || *n < 0.0 || *n > u32::MAX as f64 {
                return Err(Error::invalid("attrs: a raw word must be a u32"));
            }
            Ok(*n as u32)
        }
        JsonValue::Object(_) => {
            let mut word: u64 = 0;
            for (name, v) in values.entries().unwrap_or_default() {
                if matches!(v, JsonValue::Null) {
                    continue;
                }
                let f = field_of(schema, name)?;
                let x = encode(&f, v).ok_or_else(|| {
                    Error::invalid(format!(
                        "attrs: {name}: {} is not a valid {}{}",
                        v.to_json(),
                        f.kind.name(),
                        if f.kind == FieldType::Number {
                            format!(" ({} bits from {})", f.bits, f.min)
                        } else {
                            String::new()
                        }
                    ))
                })?;
                word |= x << f.offset;
            }
            Ok(word as u32)
        }
        _ => Err(Error::invalid(
            "attrs: expected an object of field values or a u32",
        )),
    }
}

struct Clause {
    mask: u32,
    op: u32,
    a: u32,
    b: u32,
    values: Vec<u32>,
}

const fn nothing() -> Clause {
    Clause {
        mask: 0,
        op: OP_RANGE,
        a: 1,
        b: 0,
        values: Vec::new(),
    }
}

fn show(v: &JsonValue) -> String {
    match v {
        JsonValue::Null => "null".into(),
        JsonValue::Bool(b) => b.to_string(),
        JsonValue::Number(n) => n.to_string(),
        JsonValue::String(s) => format!("{s:?}"),
        JsonValue::Array(_) => "[array]".into(),
        JsonValue::Object(_) => "{object}".into(),
    }
}

/// Compiles a filter expression against `schema` (`None`: the only field is the raw word `attrs`). An empty
/// result means no filter. Conditions are ANDed in the order of the expression.
pub fn compile_filter(schema: Option<&AttrSchema>, expr: &JsonValue) -> Result<Vec<u32>> {
    if matches!(expr, JsonValue::Null) {
        return Ok(Vec::new());
    }
    let entries = expr
        .entries()
        .ok_or_else(|| Error::invalid("filter: expected an object of field conditions"))?;
    let mut clauses: Vec<Clause> = Vec::new();
    for (name, cond) in entries {
        if name.starts_with('$') {
            return Err(Error::invalid(format!(
                "filter: unsupported operator {name} at the top level (conditions are ANDed; nest operators under a field)"
            )));
        }
        let f = field_of(schema, name)?;
        let shift = f.offset;
        let full = u32mask(f.bits);
        let mask = ((full << shift) & 0xffff_ffff) as u32;
        let eq_wrapped;
        let ops: Vec<(&str, &JsonValue)> = match cond {
            JsonValue::Object(_) => cond.entries().unwrap_or_default(),
            other => {
                eq_wrapped = other.clone();
                vec![("$eq", &eq_wrapped)]
            }
        };
        let enc = |v: &JsonValue, op: &str| -> Result<Option<u32>> {
            match v {
                JsonValue::Number(_) | JsonValue::String(_) | JsonValue::Bool(_) => {}
                _ => {
                    return Err(Error::invalid(format!(
                        "filter: {name} {op}: bad value {}",
                        show(v)
                    )))
                }
            }
            Ok(encode(&f, v).map(|x| ((x << shift) & 0xffff_ffff) as u32))
        };
        let mut lo: f64 = 0.0;
        let mut hi: f64 = full as f64;
        let mut ranged = false;
        for (op, v) in ops {
            match op {
                "$eq" => clauses.push(match enc(v, op)? {
                    Some(x) => Clause {
                        mask,
                        op: OP_EQ,
                        a: x,
                        b: 0,
                        values: Vec::new(),
                    },
                    None => nothing(),
                }),
                "$ne" => {
                    if let Some(x) = enc(v, op)? {
                        clauses.push(Clause {
                            mask,
                            op: OP_NE,
                            a: x,
                            b: 0,
                            values: Vec::new(),
                        });
                    }
                }
                "$in" | "$nin" => {
                    let arr = v.as_array().ok_or_else(|| {
                        Error::invalid(format!("filter: {name} {op}: expected an array"))
                    })?;
                    let mut xs: Vec<u32> = Vec::new();
                    for e in arr {
                        if let Some(x) = enc(e, op)? {
                            if !xs.contains(&x) {
                                xs.push(x);
                            }
                        }
                    }
                    xs.sort_unstable();
                    if op == "$in" {
                        clauses.push(if xs.is_empty() {
                            nothing()
                        } else {
                            Clause {
                                mask,
                                op: OP_IN,
                                a: 0,
                                b: 0,
                                values: xs,
                            }
                        });
                    } else if !xs.is_empty() {
                        clauses.push(Clause {
                            mask,
                            op: OP_NIN,
                            a: 0,
                            b: 0,
                            values: xs,
                        });
                    }
                }
                "$lt" | "$lte" | "$gt" | "$gte" => {
                    let n = v
                        .as_f64()
                        .filter(|n| is_int(*n) && f.kind == FieldType::Number)
                        .ok_or_else(|| {
                            Error::invalid(format!(
                                "filter: {name} {op}: needs an integer on a number field"
                            ))
                        })?;
                    let x = n - f.min as f64;
                    ranged = true;
                    match op {
                        "$lt" => hi = hi.min(x - 1.0),
                        "$lte" => hi = hi.min(x),
                        "$gt" => lo = lo.max(x + 1.0),
                        _ => lo = lo.max(x),
                    }
                }
                "$any" | "$all" | "$none" => {
                    let n = v
                        .as_f64()
                        .filter(|n| {
                            is_int(*n)
                                && f.kind == FieldType::Number
                                && *n >= 0.0
                                && *n <= 4294967295.0
                        })
                        .ok_or_else(|| {
                            Error::invalid(format!(
                                "filter: {name} {op}: needs a u32 bit mask on a number field"
                            ))
                        })?;
                    let m = (((n as u64) & full) << shift) & 0xffff_ffff;
                    if m == 0 {
                        // An empty mask: $any matches nothing, $all and $none everything.
                        if op == "$any" {
                            clauses.push(nothing());
                        }
                        continue;
                    }
                    let code = match op {
                        "$any" => OP_BITS_ANY,
                        "$all" => OP_BITS_ALL,
                        _ => OP_BITS_NONE,
                    };
                    clauses.push(Clause {
                        mask: m as u32,
                        op: code,
                        a: 0,
                        b: 0,
                        values: Vec::new(),
                    });
                }
                _ => {
                    return Err(Error::invalid(format!(
                        "filter: {name}: unknown operator {op}"
                    )))
                }
            }
        }
        if ranged {
            let lo = lo.max(0.0);
            let hi = hi.min(full as f64);
            if lo > hi {
                clauses.push(nothing());
            } else if lo > 0.0 || hi < full as f64 {
                let a = (((lo as u64) << shift) & 0xffff_ffff) as u32;
                let b = (((hi as u64) << shift) & 0xffff_ffff) as u32;
                clauses.push(Clause {
                    mask,
                    op: OP_RANGE,
                    a,
                    b,
                    values: Vec::new(),
                });
            }
        }
    }
    if clauses.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = vec![clauses.len() as u32];
    for c in clauses {
        out.extend([c.mask, c.op, c.a, c.b, c.values.len() as u32]);
        out.extend(c.values);
    }
    Ok(out)
}

/// Whether an attribute word passes compiled filter words (empty words pass everything).
pub fn filter_matches(words: &[u32], attrs: u32) -> Result<bool> {
    match thread_core::filter::AttrFilter::from_words(words)? {
        None => Ok(true),
        Some(f) => Ok(f.matches(attrs)),
    }
}
