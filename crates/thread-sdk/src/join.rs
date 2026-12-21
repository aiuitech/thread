//! Waiting for several futures at once without a runtime: [`join_all`] and [`join2`] poll their futures in turn
//! from the caller's task, so store reads issued together are in flight together.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use crate::store::BoxFuture;

enum Slot<'a, T> {
    Pending(BoxFuture<'a, T>),
    Done(Option<T>),
}

/// Runs every future to completion; the outputs are in input order.
pub fn join_all<'a, T: Send + 'a>(
    futures: Vec<BoxFuture<'a, T>>,
) -> impl Future<Output = Vec<T>> + Send + 'a {
    JoinAll {
        slots: futures.into_iter().map(Slot::Pending).collect(),
    }
}

struct JoinAll<'a, T> {
    slots: Vec<Slot<'a, T>>,
}

impl<T> Unpin for JoinAll<'_, T> {}

impl<T> Future for JoinAll<'_, T> {
    type Output = Vec<T>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Vec<T>> {
        let mut pending = false;
        for slot in self.slots.iter_mut() {
            if let Slot::Pending(f) = slot {
                match f.as_mut().poll(cx) {
                    Poll::Ready(v) => *slot = Slot::Done(Some(v)),
                    Poll::Pending => pending = true,
                }
            }
        }
        if pending {
            return Poll::Pending;
        }
        let out = self
            .slots
            .iter_mut()
            .map(|s| match s {
                Slot::Done(v) => v.take().expect("polled after completion"),
                Slot::Pending(_) => unreachable!(),
            })
            .collect();
        Poll::Ready(out)
    }
}

/// Runs every fallible future to completion and returns the outputs in order, or the first error in input order.
pub async fn try_join_all<'a, T: Send + 'a, E: Send + 'a>(
    futures: Vec<BoxFuture<'a, Result<T, E>>>,
) -> Result<Vec<T>, E> {
    join_all(futures).await.into_iter().collect()
}

/// Runs two futures to completion together.
pub fn join2<'a, A: Send + 'a, B: Send + 'a>(
    a: BoxFuture<'a, A>,
    b: BoxFuture<'a, B>,
) -> impl Future<Output = (A, B)> + Send + 'a {
    Join2 {
        a: Slot::Pending(a),
        b: Slot::Pending(b),
    }
}

struct Join2<'a, A, B> {
    a: Slot<'a, A>,
    b: Slot<'a, B>,
}

impl<A, B> Unpin for Join2<'_, A, B> {}

fn take<T>(s: &mut Slot<'_, T>) -> T {
    match s {
        Slot::Done(v) => v.take().expect("polled after completion"),
        Slot::Pending(_) => unreachable!(),
    }
}

fn poll_slot<T>(slot: &mut Slot<'_, T>, cx: &mut Context<'_>) -> bool {
    if let Slot::Pending(f) = slot {
        match f.as_mut().poll(cx) {
            Poll::Ready(v) => *slot = Slot::Done(Some(v)),
            Poll::Pending => return false,
        }
    }
    true
}

impl<A, B> Future for Join2<'_, A, B> {
    type Output = (A, B);
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<(A, B)> {
        let this = &mut *self;
        let a = poll_slot(&mut this.a, cx);
        let b = poll_slot(&mut this.b, cx);
        if !(a && b) {
            return Poll::Pending;
        }
        Poll::Ready((take(&mut this.a), take(&mut this.b)))
    }
}

/// Drives a future to completion on the current thread (tests, and callers without a runtime whose store
/// completes without one, such as [`DirBlobStore`](crate::DirBlobStore) and
/// [`MemoryBlobStore`](crate::MemoryBlobStore)). It parks the thread between polls, so a store whose futures
/// need a runtime's reactor must be driven by that runtime instead.
pub fn block_on<F: Future>(f: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Wake, Waker};
    struct ThreadWaker(std::thread::Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut f = std::pin::pin!(f);
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::park();
    }
}
