use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use crate::d3d12x::accounts::{BudgetSample, margin};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

pengvin_core::switch!(SLIM_RESERVE = "dev.gpu.slim_reserve", Nvk, Live,
    "Keeps a twelfth of an 8 or 12 GB card's memory free instead of an eighth, so more of the title's geometry leaves RAM.");

pengvin_core::switch!(pub(crate) SHARED_POOL = "dev.gpu.shared_pool", Always, Live,
    "On AMD integrated graphics, counts the carve-out and the RAM the card may use as one pool and moves no pages between them. Off, a full carve-out counts as a full card.");

/// Whether the card's own memory and the kernel's RAM side for it are the same RAM, counted as one pool.
pub(crate) fn pools_ram(ctx: &crate::vk::VkContext) -> bool {
    SHARED_POOL.on()
        && ctx.driver_id == crate::vk::ffi::VK_DRIVER_ID_MESA_RADV
        && ctx.properties.device_type == ash::vk::PhysicalDeviceType::INTEGRATED_GPU
}

/// RAM left to the rest of the system before the pool counts as empty.
const HOST_KEEPS: u64 = 512 * MIB;
/// The pool is short below this, and so is the GTT alone below half of it: memory that can only live there
/// fails at its cap, whatever the carve-out has free.
const POOL_FLOOR: u64 = GIB;

static LENT: AtomicU64 = AtomicU64::new(0);

pub fn lend(bytes: u64) {
    LENT.store(bytes, Relaxed);
}

fn lent() -> u64 {
    LENT.load(Relaxed)
}

const FIRMWARE_AND_TABLES: u64 = 320 * MIB;
const STRAYS_AT_ONCE: u64 = 256 * MIB;

static COUNTS_ALL: AtomicBool = AtomicBool::new(false);
static STRAYS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_strays(bytes: Option<u64>) {
    COUNTS_ALL.store(bytes.is_some(), Relaxed);
    STRAYS.store(bytes.unwrap_or(0), Relaxed);
}

pub fn kept_in_ram(card: &BudgetSample) -> u64 {
    card.evicted_vram.max(STRAYS.load(Relaxed))
}

pub(crate) fn headroom(plain: u64) -> u64 {
    if COUNTS_ALL.load(Relaxed) { plain / 2 } else { plain }
}

fn for_strays() -> u64 {
    STRAYS.load(Relaxed).min(STRAYS_AT_ONCE)
}

/// How much of the card's memory stays free. A 4 GB card keeps less: 1280 MiB is a third of it, and a run
/// needs more than the rest, so memory would always count as low.
pub fn reserve(total: u64) -> u64 {
    let counted = if COUNTS_ALL.load(Relaxed) { FIRMWARE_AND_TABLES } else { 0 };
    plain_reserve(total).saturating_sub(counted).saturating_add(for_strays()).min(total)
}

fn plain_reserve(total: u64) -> u64 {
    if total == 0 {
        return 0;
    }
    if total < 15 * GIB && SLIM_RESERVE.on() {
        return (total / 12).max(512 * MIB);
    }
    let least = if total >= 15 * GIB {
        2 * GIB
    } else if (3 * GIB..5 * GIB).contains(&total) {
        512 * MIB
    } else {
        1280 * MIB
    };
    (total / 8).max(least)
}

impl BudgetSample {
    /// This sample for a card that shares the machine's RAM, `available` of it free. The kernel counts a buffer
    /// that may live on either side as evicted while it is in the GTT; here that is a normal place for it.
    pub(crate) fn pooled(self, available: u64) -> Self {
        Self { evicted_vram: 0, shared_room: Some(available.saturating_sub(HOST_KEEPS)), ..self }
    }

    fn gtt_free(self) -> u64 {
        self.gtt_total.saturating_sub(self.gtt_used)
    }

    /// The memory the card can use: its own, and the GTT too where both are the machine's RAM.
    fn card_total(self) -> u64 {
        if self.shared_room.is_some() { self.vram_total.saturating_add(self.gtt_total) } else { self.vram_total }
    }

    fn card_left(self) -> u64 {
        let own = self.vram_total.saturating_sub(self.vram_used);
        own.saturating_add(self.shared_room.map_or(0, |room| room.min(self.gtt_free())))
    }

    pub fn card_free(self, heap_free: u64) -> u64 {
        self.card_unused(heap_free).saturating_add(lent())
    }

    fn card_unused(self, heap_free: u64) -> u64 {
        if self.vram_total == 0 {
            heap_free
        } else {
            heap_free.min(self.card_left())
        }
    }

    pub fn vram_low(self) -> bool {
        self.card_free(u64::MAX) < reserve(self.card_total())
    }

    pub fn ram_side_room(self) -> i64 {
        self.ram_side_left(margin(self.gtt_total))
    }

    pub(crate) fn ram_side_last_room(self) -> i64 {
        self.ram_side_left(margin(self.gtt_total) / 2)
    }

    fn ram_side_left(self, keep: u64) -> i64 {
        if self.gtt_total == 0 {
            return i64::MAX;
        }
        self.gtt_total as i64 - keep as i64 - self.gtt_used as i64
    }

    pub fn gtt_deficit(self) -> u64 {
        if self.shared_room.is_some() {
            return POOL_FLOOR.saturating_sub(self.card_left())
                .max((POOL_FLOOR / 2).saturating_sub(self.gtt_free()));
        }
        match self.gtt_total {
            0 => 0,
            total if total <= 16 * GIB => (4 * GIB).saturating_sub(total.saturating_sub(self.gtt_used))
                .max(self.gtt_used.saturating_sub(total.saturating_sub(4 * GIB))),
            total => (3 * GIB).saturating_sub(total.saturating_sub(self.gtt_used))
                .max(self.gtt_used.saturating_sub(12 * GIB)),
        }
    }

    pub fn gtt_ease(self) -> u64 {
        const CLEAR: u64 = 512 * MIB;
        if self.shared_room.is_some() {
            return self.card_left().saturating_sub(POOL_FLOOR)
                .min(self.gtt_free().saturating_sub(POOL_FLOOR / 2))
                .saturating_sub(CLEAR);
        }
        let most = match self.gtt_total {
            0 => return u64::MAX,
            total if total <= 16 * GIB => total.saturating_sub(4 * GIB),
            total => total.saturating_sub(3 * GIB).min(12 * GIB),
        };
        most.saturating_sub(self.gtt_used + CLEAR)
    }

    pub fn displaced(self) -> u64 {
        if self.evicted_vram >= 64 * MIB { self.evicted_vram.max(256 * MIB) } else { 0 }
    }

    pub fn reclaim(self) -> u64 {
        self.displaced().max(self.gtt_deficit())
    }

    pub fn tight(self) -> bool {
        self.vram_low() || self.evicted_vram > 0 || self.gtt_deficit() != 0
    }
}

#[derive(Clone, Copy)]
pub struct HeapBudget {
    pub free: u64,
    pub headroom: u64,
    pub reserve: u64,
    over: u64,
    pub(crate) known: bool,
}

impl HeapBudget {
    pub fn new(capacity: u64, target: u64, used: u64, headroom: u64) -> Self {
        let target = capacity.min(target);
        Self {
            known: target != 0,
            free: target.saturating_sub(used),
            headroom,
            reserve: reserve(capacity).max(headroom),
            over: used.saturating_sub(target),
        }
    }

    pub fn least(self) -> u64 {
        (self.reserve / 2).max(2 * self.headroom)
    }

    pub fn available(self) -> u64 {
        self.free.saturating_sub(self.headroom)
    }

    /// What may still be taken with `reserve` left free and the card's evicted bytes back on it.
    /// The kernel can leave a few evicted bytes in RAM for good, so they cost their own size and
    /// not all the room.
    pub fn beyond(self, sample: BudgetSample, reserve: u64) -> u64 {
        sample.card_free(self.free).saturating_sub(reserve).saturating_sub(sample.evicted_vram)
    }

    pub fn optional(self, sample: BudgetSample) -> u64 {
        if sample.gtt_deficit() != 0 {
            return 0;
        }
        self.beyond(sample, self.reserve)
    }

    pub fn lendable(self, sample: BudgetSample) -> u64 {
        if sample.evicted_vram != 0 || sample.gtt_deficit() != 0 {
            return 0;
        }
        sample.card_unused(self.free).saturating_sub(self.reserve + RESIDENCY_STEP)
    }

    pub fn reclaim(self, sample: BudgetSample) -> u64 {
        self.reserve.saturating_add(self.over).saturating_sub(sample.card_unused(self.free))
            .max(sample.displaced())
    }
}

pub struct ImageBudget {
    last: Option<Arc<BudgetSample>>,
    pub used: u64,
    pub cap: u64,
}

impl Default for ImageBudget {
    fn default() -> Self {
        Self { last: None, used: 0, cap: 4 * GIB }
    }
}

impl ImageBudget {
    pub fn update(&mut self, sample: Arc<BudgetSample>, (used, resident): (u64, u64)) -> u64 {
        self.used = used;
        if self.last.as_ref().is_none_or(|last| !Arc::ptr_eq(last, &sample)) {
            self.cap = self.target(*sample, resident.max(used));
            self.last = Some(sample);
        }
        used.saturating_sub(self.cap)
    }

    fn target(&self, sample: BudgetSample, resident: u64) -> u64 {
        let total = sample.card_total();
        if total == 0 {
            return 4 * GIB;
        }
        let align = |bytes| bytes / RESIDENCY_STEP * RESIDENCY_STEP;
        let floor = (total / 4).clamp(GIB, 2 * GIB);
        let ceiling = if total < 15 * GIB {
            align(total * 2 / 5).clamp(floor, 5 * GIB)
        } else {
            (total / 2).max(4 * GIB)
        };
        let slack = 512 * MIB;
        let other = total.saturating_sub(sample.card_left()).saturating_sub(resident).saturating_sub(lent());
        let room = total.saturating_sub(reserve(total)).saturating_sub(other).saturating_sub(slack);
        let debt = sample.reclaim();
        let tight = sample.vram_low() || debt != 0;
        let target = if tight {
            let limit = if debt == 0 {
                room
            } else {
                room.min(resident.saturating_sub(slack).min(self.cap).saturating_sub(debt))
            };
            align(limit).clamp(floor, ceiling).min(self.cap)
        } else {
            align(room).clamp(self.cap.min(4 * GIB).min(ceiling), ceiling)
        };
        let change = self.cap.abs_diff(target);
        if tight && (change >= RESIDENCY_STEP || sample.displaced() != 0 || target == floor) {
            target.max(self.cap.saturating_sub(GIB))
        } else if target > self.cap && change >= 384 * MIB {
            target.min(self.cap + 512 * MIB)
        } else if !tight && target < self.cap && change >= 256 * MIB {
            target.max(self.cap - 256 * MIB)
        } else {
            self.cap
        }
    }
}

pub(crate) const RESIDENCY_STEP: u64 = 64 << 20;
const SETTLE_TICKS: usize = 20;
const STABLE_TICKS: usize = 50;
const BURST_FADE: u64 = 512;

pub(crate) struct Migration {
    pub settled: u64,
    pub held: u64,
    pub reserve: u64,
    pub urgent: bool,
    pub trim: bool,
    pub keep_free: u64,
}

#[derive(Default)]
pub(crate) struct Load {
    open: VecDeque<u64>,
    burst: u64,
}

impl Load {
    pub(crate) fn migration(&mut self, free: u64, headroom: u64, ours: u64, tight: bool) -> Migration {
        let open = free.saturating_add(ours);
        self.note(open);
        let reserve = headroom
            .saturating_add(self.burst)
            .clamp(2 * headroom, 4 * headroom)
            .saturating_add(for_strays());
        let urgent = free < headroom / 2;
        let seen = if free < headroom {
            open
        } else {
            self.most(SETTLE_TICKS)
        };
        let least = self.least();
        let held = seen.saturating_sub(least);
        let settled = seen.saturating_sub(ours);
        let trim = if tight {
            least.saturating_sub(ours) < reserve + 2 * RESIDENCY_STEP
        } else {
            settled < reserve + RESIDENCY_STEP
        };
        Migration {
            settled, held, reserve, urgent, trim,
            keep_free: reserve.saturating_add(open.saturating_sub(least)),
        }
    }

    fn note(&mut self, open: u64) {
        if self.open.len() == STABLE_TICKS {
            self.open.pop_front();
        }
        self.open.push_back(open);
        self.burst = (self.burst - self.burst / BURST_FADE).max(self.deepest_dip());
    }

    fn most(&self, ticks: usize) -> u64 {
        self.open
            .iter()
            .rev()
            .take(ticks)
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn least(&self) -> u64 {
        self.open.iter().copied().min().unwrap_or(0)
    }

    fn deepest_dip(&self) -> u64 {
        let mut after = [0u64; STABLE_TICKS];
        let mut most = 0u64;
        for (i, &open) in self.open.iter().enumerate().rev() {
            most = most.max(open);
            after[i] = most;
        }
        let mut before = 0u64;
        let mut deepest = 0u64;
        for (i, &open) in self.open.iter().enumerate() {
            before = before.max(open);
            deepest = deepest.max(before.min(after[i]) - open);
        }
        deepest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Steam Deck with a 4 GB carve-out, 3.6 GB of it used.
    fn deck() -> BudgetSample {
        BudgetSample {
            vram_used: 3686 * MIB,
            vram_total: 4 * GIB,
            gtt_used: GIB,
            gtt_total: 6 * GIB,
            evicted_vram: 700 * MIB,
            shared_room: None,
        }
    }

    #[test]
    fn a_nearly_full_carve_out_is_not_a_full_card_where_ram_is_shared() {
        assert!(deck().vram_low() && deck().tight() && deck().reclaim() != 0);
        let pooled = deck().pooled(5 * GIB);
        assert!(!pooled.vram_low() && !pooled.tight());
        assert_eq!(pooled.reclaim(), 0);
        assert_eq!(pooled.card_free(u64::MAX), 410 * MIB + 5 * GIB - HOST_KEEPS);
    }

    #[test]
    fn the_pool_is_bound_by_the_heap_the_gtt_and_the_free_ram() {
        assert_eq!(deck().pooled(5 * GIB).card_free(GIB), GIB);
        assert_eq!(deck().pooled(64 * GIB).card_free(u64::MAX), 410 * MIB + 5 * GIB);
        let no_ram = deck().pooled(600 * MIB);
        assert!(no_ram.tight() && no_ram.gtt_deficit() != 0 && no_ram.gtt_ease() == 0);
        let gtt_full = BudgetSample { vram_used: 0, gtt_used: 6 * GIB - 100 * MIB, ..deck() }.pooled(8 * GIB);
        assert_eq!(gtt_full.gtt_deficit(), 412 * MIB);
    }

    #[test]
    fn images_keep_their_memory_past_the_carve_out() {
        let resident = 3 * GIB;
        let cap = |sample| {
            let mut images = ImageBudget::default();
            for _ in 0..8 {
                images.update(Arc::new(sample), (resident, resident));
            }
            images.cap
        };
        assert!(cap(deck()) < resident);
        assert!(cap(deck().pooled(5 * GIB)) >= resident);
    }

    #[test]
    fn a_discrete_card_counts_only_its_own_memory() {
        let card = BudgetSample { vram_used: 2 * GIB, vram_total: 8 * GIB, gtt_total: 16 * GIB, ..Default::default() };
        assert_eq!(card.card_free(u64::MAX), 6 * GIB);
        assert_eq!(card.card_total(), 8 * GIB);
    }
}
