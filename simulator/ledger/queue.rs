//! Requests waiting to start, in order.

use std::cmp::Reverse;
use std::collections::{btree_set, BTreeSet, BinaryHeap};
use std::iter::Peekable;

use common::{RequestId, Time};

use crate::request::{Facts, ReqView};
use crate::{Draft, Key, Rank};

/// Which waiting request goes first: the smallest key. Equal keys keep the
/// order in which requests joined the queue.
pub trait Order {
    /// The smallest key `request` can have as long as it waits. The queue is
    /// kept sorted by it, so that a step looks only at the front.
    fn best(&self, request: &Facts) -> Key;

    /// Its key now, if that depends on the time or on what is in memory;
    /// never below [`Self::best`]. A prefix lost must not make it smaller.
    fn key(&self, request: &ReqView, _now: Time) -> Key {
        self.best(request)
    }
}

/// Key, then position in the queue.
type Place = (Key, u64, RequestId);

#[derive(Clone, Debug, Default)]
pub(crate) struct Queue {
    by_best: BTreeSet<Place>,
}

impl Queue {
    pub(crate) fn insert(&mut self, place: Place) {
        assert!(self.by_best.insert(place), "waits twice");
    }

    pub(crate) fn remove(&mut self, place: &Place) {
        assert!(self.by_best.remove(place), "does not wait");
    }

    pub(crate) fn len(&self) -> usize {
        self.by_best.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.by_best.is_empty()
    }

    pub(crate) fn ids(&self) -> impl Iterator<Item = RequestId> + '_ {
        self.by_best.iter().map(|&(_, _, id)| id)
    }
}

/// The waiting requests of one rank by their keys now, each handed out once.
pub struct InOrder<'a> {
    rank: Rank,
    /// Those whose key now was not read yet, by the best it can be.
    unread: Peekable<btree_set::Iter<'a, Place>>,
    read: BinaryHeap<Reverse<Place>>,
}

impl<'a> InOrder<'a> {
    pub(crate) fn new(queue: &'a Queue, rank: Rank) -> Self {
        Self {
            rank,
            unread: queue.by_best.iter().peekable(),
            read: BinaryHeap::new(),
        }
    }

    pub fn next(&mut self, draft: &Draft) -> Option<RequestId> {
        loop {
            let first = self.read.peek().map(|&Reverse(place)| place);
            if let Some(&&unread) = self.unread.peek() {
                if first.is_none_or(|first| unread < first) {
                    self.unread.next();
                    self.read.push(Reverse(self.place(draft, unread)));
                    continue;
                }
            }
            let first = first?;
            self.read.pop();
            // An action since it was read may have evicted its prefix.
            let now = self.place(draft, first);
            if now <= first {
                return Some(first.2);
            }
            self.read.push(Reverse(now));
        }
    }

    fn place(&self, draft: &Draft, (_, position, id): Place) -> Place {
        (draft.key(id, self.rank), position, id)
    }
}
