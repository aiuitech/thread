//! The error of every reader and writer call.

use std::fmt;

use crate::store::StoreError;

/// What went wrong, with the HTTP-like status the TypeScript SDK gives the same failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// An object the index names is missing, or there is no published index (404).
    NotFound,
    /// The request is not valid for this index (400): a bad parameter, a filter on an unknown field.
    Invalid,
    /// An object does not have the expected format (500).
    Corrupt,
    /// The store failed (502).
    Store,
    /// A write lost to another one (409): the generation exists, or the commit lost the race too many times.
    Conflict,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
}

impl Error {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Error {
        Error {
            kind,
            message: message.into(),
        }
    }
    pub fn not_found(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::NotFound, message)
    }
    pub fn invalid(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::Invalid, message)
    }
    pub fn corrupt(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::Corrupt, message)
    }
    pub fn conflict(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::Conflict, message)
    }
    /// 404, 400, 500, 502 or 409.
    pub fn status(&self) -> u16 {
        match self.kind {
            ErrorKind::NotFound => 404,
            ErrorKind::Invalid => 400,
            ErrorKind::Corrupt => 500,
            ErrorKind::Store => 502,
            ErrorKind::Conflict => 409,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

impl From<StoreError> for Error {
    fn from(e: StoreError) -> Error {
        let kind = match e {
            StoreError::OutOfRange { .. } => ErrorKind::Corrupt,
            StoreError::BadKey(_) => ErrorKind::Invalid,
            StoreError::Io(_) => ErrorKind::Store,
            StoreError::ReadOnly => ErrorKind::Invalid,
        };
        Error::new(kind, e.to_string())
    }
}

impl From<thread_core::FormatError> for Error {
    fn from(e: thread_core::FormatError) -> Error {
        Error::corrupt(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
