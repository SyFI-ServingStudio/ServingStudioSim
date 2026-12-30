//! Loading areas: the room a staged read of a host tier lands in.
//!
//! Each area is a fraction of its tier. HBM's, in tier tokens, takes every
//! read; with an SSD behind DRAM, DRAM's takes an SSD read before it hops on
//! to HBM's. A read may start in an area it fits in, or in an empty one (a
//! read larger than the whole area); it holds its share until the store gives
//! it back.

use serde::Serialize;

/// The loading area a staged read lands in first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadingQueue {
    /// HBM's: a read from the fastest tier, or from SSD without a DRAM area.
    Hbm,
    /// DRAM's: an SSD read, which then hops on to HBM's.
    Dram,
}

/// What a staged read holds in the loading areas, in tier tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedCharge {
    pub queue: LoadingQueue,
    /// In HBM's area: what lands in HBM.
    pub(crate) landed: u64,
    /// In DRAM's area (an SSD read): what the tier reads.
    pub(crate) read: u64,
}

impl StagedCharge {
    /// Its share of `queue`'s area.
    fn in_area(self, queue: LoadingQueue) -> u64 {
        match queue {
            LoadingQueue::Hbm => self.landed,
            LoadingQueue::Dram => self.read,
        }
    }
}

/// Room staged reads land in, in tier tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LoadingArea {
    size: u64,
    used: u64,
}

impl LoadingArea {
    /// Whether a read of `charge` may start: it fits, or the area is empty.
    fn fits(self, charge: u64) -> bool {
        self.used == 0 || self.used + charge <= self.size
    }
}

/// One partition's loading areas.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoadingAreas {
    fraction: f64,
    hbm: LoadingArea,
    /// Size 0 without an SSD behind DRAM.
    dram: LoadingArea,
}

/// A chain's loading areas, for `kv_cache.json`; in tier tokens.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct LoadingReport {
    pub fraction: f64,
    pub hbm_area: u64,
    pub dram_area: u64,
}

impl LoadingAreas {
    pub(crate) fn new(fraction: f64, hbm: u64, dram: u64) -> Self {
        let area = |size| LoadingArea { size, used: 0 };
        Self {
            fraction,
            hbm: area(hbm),
            dram: area(dram),
        }
    }

    /// Whether an SSD read lands in DRAM's area first.
    pub(crate) fn has_dram(&self) -> bool {
        self.dram.size > 0
    }

    fn area_mut(&mut self, queue: LoadingQueue) -> &mut LoadingArea {
        match queue {
            LoadingQueue::Hbm => &mut self.hbm,
            LoadingQueue::Dram => &mut self.dram,
        }
    }

    /// Whether `queue`'s area has room for the read `charge` describes.
    pub(crate) fn fits(&self, queue: LoadingQueue, charge: StagedCharge) -> bool {
        let area = match queue {
            LoadingQueue::Hbm => self.hbm,
            LoadingQueue::Dram => self.dram,
        };
        area.fits(charge.in_area(queue))
    }

    /// The read `charge` describes takes its share of `queue`'s area.
    pub(crate) fn take(&mut self, queue: LoadingQueue, charge: StagedCharge) {
        self.area_mut(queue).used += charge.in_area(queue);
    }

    /// The read `charge` describes gives its share of `queue`'s area back.
    pub(crate) fn release(&mut self, queue: LoadingQueue, charge: StagedCharge) {
        self.area_mut(queue).used -= charge.in_area(queue);
    }

    pub(crate) fn report(&self) -> LoadingReport {
        LoadingReport {
            fraction: self.fraction,
            hbm_area: self.hbm.size,
            dram_area: self.dram.size,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_starts_in_an_area_it_fits_in_or_an_empty_one() {
        let area = |used| LoadingArea { size: 100, used };
        assert!(area(0).fits(500));
        assert!(area(40).fits(60));
        assert!(!area(41).fits(60));
    }
}
