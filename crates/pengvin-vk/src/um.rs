use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Once, OnceLock};
use pengvin_linux::mem::{Access, far};
use pengvin_probe::{Mutex, MutexGuard};

use crate::cpu_only::CardStep;
use crate::fast_hash::FastMap;
use crate::residency::{Load, Migration, RESIDENCY_STEP};
use crate::vk::host::{ProviderFacts, Rdna};
use crate::vk::provider::PageAction;
use crate::vk::sent::idle;

use pengvin_win32::winmem as mem;
use smallvec::SmallVec;

use pace::{Card, Pace};

pub mod arena;
pub mod bind_stats;
pub(crate) mod binds;
mod dense;
pub mod nvk;
mod pace;
pub mod swaps;
#[cfg(test)]
mod tests;

const K64: usize = 64 << 10;

pub const CELL: usize = 4 << 20;

/// NVIDIA: the arena's hole near the top of the title's space, which the title's other memory
/// never reaches; the arena keeps a part of its own above it. Its top is [`HostWindow::heaps`];
/// below them the driver places the address range each heap's imported memory takes, which
/// capture replay makes it give.
pub const HOST_HOLE: std::ops::Range<usize> = (121 << 30)..(127 << 30);

static HOST_HEAPS: AtomicBool = AtomicBool::new(false);

/// Where the title's memory goes once the arena has left [`HOST_HOLE`] to the heaps it reads
/// from RAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostWindow {
    /// The title's heaps of the boot pool's kind: the card reads each from RAM where it lands, so
    /// they take none of its memory.
    pub heaps: std::ops::Range<usize>,
    /// Everything else stays below this.
    pub floor: usize,
}

pub const HOST_WINDOW: HostWindow = HostWindow { heaps: (124 << 30)..HOST_HOLE.end, floor: HOST_HOLE.start };

pub fn host_window() -> Option<HostWindow> {
    HOST_HEAPS.load(Ordering::Acquire).then_some(HOST_WINDOW)
}

pengvin_core::switch!(GEOMETRY_FIRST = "dev.gpu.geometry_first", Nvidia, Live,
    "The title's geometry and graphics heap take the room kept free on the card instead of going to RAM.");
pengvin_core::switch!(TARGETS_FIRST = "dev.gpu.targets_first", Always, Live,
    "Render targets that fell into RAM trade places with cold textures while the card is full. Off, they wait for room that streaming takes first.");
pengvin_core::switch!(HEAP_PARTS = "dev.gpu.heap_parts", Nvk, Launch,
    "Splits the title's graphics heap so its descriptor tables and constants can live on the card. Off, card_constants, card_skins and card_scene_tables do nothing.");
pengvin_core::switch!(IDLE_YIELDS = "dev.gpu.idle_yields", NvidiaAndNvk, Live,
    "Unused textures and streamed blocks leave the card while something in use waits in RAM.");
pengvin_core::switch!(STREAMED_FIRST = "dev.gpu.streamed_first", Always, Live,
    "Memory the card has not read for 20 s leaves it for streamed models that wait in RAM. Off, they only get the room that is left over.");
pengvin_core::switch!(PATIENT_MOVES = "dev.gpu.patient_moves", Nvk, Live,
    "Moves the title's memory between RAM and the card when the card has nothing to do, and asks a busy card less often after each refusal.");
pengvin_core::switch!(QUEUED_MOVES = "dev.gpu.queued_moves", Nvk, Live,
    "Moves the title's memory in small steps even while the card is busy. Needs a Nouveau module that queues moves behind the card's work.");
pengvin_core::switch!(HELD_MOVES = "dev.gpu.held_moves", Nvk, Live,
    "Holds the title's lists back until the card has finished, once a busy card has refused to move its memory. Off, memory that fell into RAM stays there while frames are slow.");

pengvin_core::switch!(WRITTEN_ON_CARD = "dev.gpu.written_on_card", Nvk, Launch,
    "Keeps the buffers that shaders write on the card when it runs out of room, and textures leave instead.");
pengvin_core::switch!(STREAMED_COPIES = "dev.gpu.streamed_copies", Nvk, Launch,
    "Streamed models stay in RAM for the title, and the card reads its own copy of them. Off, the title reads them from the card.", suspect);
pengvin_core::switch!(JOINED_BINDS = "dev.gpu.joined_binds", Nvk, Live,
    "Shows the card all new streamed blocks in one step at the next submission. Off, each block stops every queue on the thread that loads it.");
pengvin_core::switch!(WHOLE_BLOCKS = "dev.gpu.whole_blocks", Nvk, Live,
    "Shows a streamed block whole the first time any of it is used, not 64 KiB at a time.");
pengvin_core::switch!(RECORDS_IN_RAM = "dev.gpu.records_in_ram", Nvidia, Live,
    "Keeps object records the title both reads and updates in RAM, and sends the card each change. Off, one update has the title read 64 KiB around it from the card for two seconds.");
pengvin_core::switch!(TRANSIENT_IN_RAM = "dev.gpu.transient_in_ram", Never, Launch,
    "The title's transient pool stays in RAM: its render targets have card memory of ours, only its buffers are read over PCIe.");
const TRANSIENT_LEAST: u64 = 256 << 20;

static TEXTURES_WAIT: AtomicU64 = AtomicU64::new(0);
static GEOMETRY_WAITS: AtomicU64 = AtomicU64::new(0);
static GEOMETRY_COLD_WAITS: AtomicU64 = AtomicU64::new(0);
static STREAMED_WAITS: AtomicU64 = AtomicU64::new(0);
static STREAMED_OWED: AtomicU64 = AtomicU64::new(0);
static STREAMED_ROOM: AtomicU64 = AtomicU64::new(0);

pub fn streamed_wait(bytes: u64, owed: u64) {
    STREAMED_WAITS.store(bytes, Ordering::Relaxed);
    STREAMED_OWED.store(owed, Ordering::Relaxed);
}

pub fn take_streamed_room(bytes: u64) -> bool {
    STREAMED_ROOM.try_update(Ordering::Relaxed, Ordering::Relaxed, |room| room.checked_sub(bytes)).is_ok()
}

pub fn textures_wait(bytes: u64) {
    TEXTURES_WAIT.store(bytes, Ordering::Relaxed);
}

pub fn waiting() -> u64 {
    if !IDLE_YIELDS.on() {
        return 0;
    }
    TEXTURES_WAIT.load(Ordering::Relaxed) + GEOMETRY_WAITS.load(Ordering::Relaxed) + crate::vk::memory::targets_in_ram()
}

/// Geometry/committed pools waiting in RAM (excluding evicted textures and non-migrating render targets).
pub fn geometry_waiting() -> u64 {
    if !IDLE_YIELDS.on() {
        return 0;
    }
    GEOMETRY_WAITS.load(Ordering::Relaxed)
}

/// Geometry/committed pools and render targets waiting in RAM (excluding evicted textures).
pub fn geometry_and_targets_waiting() -> u64 {
    if !IDLE_YIELDS.on() {
        return 0;
    }
    GEOMETRY_WAITS.load(Ordering::Relaxed) + crate::vk::memory::targets_in_ram()
}

/// Cold geometry/committed pages in RAM excluded from `geometry_and_targets_waiting()`.
pub fn cold_geometry_waiting() -> u64 {
    GEOMETRY_COLD_WAITS.load(Ordering::Relaxed)
}

/// Last migration reserve computed by `settle_residency` (before `STREAMED_OWED` adjustment).
pub fn residency_reserve() -> u64 {
    RESIDENCY_RESERVE.load(Ordering::Relaxed)
}

pub fn waiting_for_card() -> u64 {
    let Some(um) = initialized() else {
        return 0;
    };
    if !shared() {
        return GEOMETRY_WAITS.load(Ordering::Relaxed);
    }
    let wanting: Vec<(binds::Name, u64)> = um
        .state()
        .pools
        .iter()
        .flatten()
        .filter(|pool| pool.want_card && !pool.dead && pool.views != 0 && matches!(pool.origin, Origin::TitleCommitted | Origin::TitlePages))
        .map(|pool| (pool.name, pool.bytes))
        .collect();
    let homes = homes();
    let homed = |name: &binds::Name| homes.as_ref().is_some_and(|homes| homes.spots.contains_key(name));
    let waits = wanting.iter().filter(|(name, _)| !homed(name)).map(|(_, bytes)| bytes).sum();
    GEOMETRY_WAITS.store(waits, Ordering::Relaxed);
    waits
}

const SECTION: u64 = 32 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionPage {
    pub page: (u64, u32),
    pub from: u32,
    pub to: u32,
}

pub fn section_pages(at: usize, len: usize) -> Option<Vec<SectionPage>> {
    let state = initialized()?.state();
    let end = at.checked_add(len)?;
    let mut next = at;
    let mut out = Vec::with_capacity(len / K64 + 2);
    for (lo, hi, id, offset) in views_over(&state.views, at, end) {
        let pool = state.pools.get(id as usize)?.as_ref()?;
        if lo != next || pool.origin != Origin::TitlePages || pool.bytes < SECTION {
            return None;
        }
        next = hi;
        let last = offset + (hi - lo) as u64;
        let mut here = offset;
        while here < last {
            let page = here / K64 as u64;
            let stop = ((page + 1) * K64 as u64).min(last);
            out.push(SectionPage { page: (pool.name.id(), page as u32), from: (here % K64 as u64) as u32, to: (stop - page * K64 as u64) as u32 });
            here = stop;
        }
    }
    (next == end && len != 0).then_some(out)
}

pub fn covered_by_images() -> u64 {
    let Some(um) = initialized() else {
        return 0;
    };
    let mut images: Vec<(usize, usize)> =
        lock(&MARKS).1.values().filter(|mark| mark.2 == Keep::Host).map(|&(at, len, _)| (at, at.saturating_add(len))).collect();
    images.sort_unstable();
    images.dedup_by(|next, run| {
        let joins = next.0 <= run.1;
        if joins {
            run.1 = run.1.max(next.1);
        }
        joins
    });
    let homed: BTreeSet<binds::Name> = homes().map(|homes| homes.spots.keys().copied().collect()).unwrap_or_default();
    let views: Vec<(usize, usize, u32, u64)> = {
        let state = um.state();
        let on_card: Vec<bool> = state
            .pools
            .iter()
            .map(|pool| {
                pool.as_ref().is_some_and(|pool| {
                    pool.bytes >= GRAIN && matches!(pool.origin, Origin::TitleCommitted | Origin::TitlePages) && (pool.vram || homed.contains(&pool.name))
                })
            })
            .collect();
        state.views.iter().filter(|(_, view)| on_card[view.1 as usize]).map(|(&at, &(len, id, offset))| (at, len, id, offset)).collect()
    };
    let mut pages: HashMap<(u32, u64), bool> = HashMap::new();
    for (at, len, id, offset) in views {
        for page in (0..len).step_by(K64) {
            let (from, to) = (at + page, at + (page + K64).min(len));
            let run = images.partition_point(|run| run.0 <= from);
            let covered = run > 0 && images[run - 1].1 >= to;
            *pages.entry((id, (offset + page as u64) / K64 as u64)).or_insert(true) &= covered;
        }
    }
    pages.values().filter(|&&covered| covered).count() as u64 * K64 as u64
}

static SHARED: AtomicBool = AtomicBool::new(false);

/// Whether the card reads and writes the title's own RAM instead of a copy of it (`dev.unified_nvidia`).
pub fn shared() -> bool {
    SHARED.load(Ordering::Acquire)
}

pub(crate) fn share_ram() {
    SHARED.store(true, Ordering::Release);
}

/// The end of the title's space for anything but the heaps in the [`host_window`].
pub fn space_end() -> usize {
    host_window().map_or(SPACE.1, |window| window.floor)
}

pub(crate) fn heaps_from_host() {
    HOST_HEAPS.store(true, Ordering::Release);
}
pub const SPACE: (usize, usize) = (pengvin_linux::mem::SPACE.start, pengvin_linux::mem::SPACE.end);
pub const SECTIONS: usize = 0x7556_0000_0000;

const DEVICE_LOCAL: u32 = 1;
const HOST_VISIBLE: u32 = 2;
const HOST_COHERENT: u32 = 4;
const HOST_CACHED: u32 = 8;
const GRAIN: u64 = 2 << 20;
const GTT_PAGE: u64 = 1 << 20;
const ROOMY_MAPS: u64 = 1 << 18;


#[derive(Clone, Copy)]
struct Page {
    card: bool,
    gone: bool,
    moving: bool,
    had_title_view: bool,
    noted: bool,
    forecast: bool,
    activity: Activity,
    last: u32,
    asked: u32,
    how: Asked,
}

impl Page {
    fn unread_for(&self, tick: u32, ticks: u32) -> bool {
        self.noted && tick.wrapping_sub(self.last) >= ticks
    }
}

#[derive(Clone, Copy, Default)]
struct Activity {
    tick: u32,
    gpu: u32,
    writes: u32,
}

impl Activity {
    fn at(self, tick: u32) -> Self {
        let age = tick.wrapping_sub(self.tick);
        Self {
            tick,
            gpu: self.gpu.checked_shl(age).unwrap_or_default(),
            writes: self.writes.checked_shl(age).unwrap_or_default(),
        }
    }

    fn note(&mut self, tick: u32, written: bool) {
        *self = self.at(tick);
        if written {
            self.writes |= 1;
        } else {
            self.gpu |= 1;
        }
    }

    fn priority(self, tick: u32, last: u32) -> i8 {
        if tick.wrapping_sub(last) >= IDLE_TICKS {
            return i8::MIN;
        }
        let recent = self.at(tick);
        let uses = recent.gpu.count_ones();
        if uses < 2 && recent.writes.count_ones() >= 2 {
            -1
        } else {
            uses as i8
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Asked {
    Never,
    BeforeMapped,
    QueuesIdle,
    Forced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    TitleCommitted,
    TitlePages,
    TitleResources,
    Images,
    Ours,
}

pub const ORIGINS: [Origin; 5] = [Origin::TitleCommitted, Origin::TitlePages, Origin::TitleResources, Origin::Images, Origin::Ours];

struct Pool {
    origin: Origin,
    name: binds::Name,
    vram: bool,
    bytes: u64,
    views: u64,
    dead: bool,
    want_card: bool,
    pages: Vec<Page>,
    places: Vec<Place>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Place {
    name: u64,
    views: u32,
}

const PLACE: u64 = K64 as u64;
static RENAMED: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);

impl Pool {
    fn paged(&self) -> bool {
        matches!(self.name, binds::Name::Pool(_))
    }

    fn plain(&self) -> bool {
        matches!(self.name, binds::Name::Plain(_))
    }

    fn places_in(&mut self, offset: u64, len: u64) -> impl Iterator<Item = (u64, &mut Place)> {
        let (first, end) = (offset / PLACE, offset.saturating_add(len).div_ceil(PLACE));
        (first..end).zip(self.places.iter_mut().skip(first as usize))
    }

    fn name_places(&mut self, at: usize, offset: u64, len: u64) {
        if self.places.is_empty() {
            self.places = vec![Place::default(); self.bytes.div_ceil(PLACE) as usize];
        }
        for (k, place) in self.places_in(offset, len) {
            if place.views == 0 {
                let name = (at as u64).wrapping_sub(offset).wrapping_add(k * PLACE);
                let before = std::mem::replace(&mut place.name, name);
                if before != 0 && before != name {
                    RENAMED.fetch_add(1, Ordering::Relaxed);
                }
            }
            place.views += 1;
        }
    }

    fn leave_places(&mut self, offset: u64, len: u64) {
        for (_, place) in self.places_in(offset, len) {
            place.views = place.views.saturating_sub(1);
        }
    }

    fn named(&self, offset: u64) -> Option<u64> {
        let place = self.places.get((offset / PLACE) as usize).filter(|place| place.views != 0)?;
        Some(place.name.wrapping_add(offset % PLACE))
    }
}

fn pages_of(bytes: u64, card: bool) -> Vec<Page> {
    vec![
        Page {
            card,
            gone: false,
            moving: false,
            had_title_view: false,
            noted: false,
            forecast: false,
            activity: Activity::default(),
            last: 0,
            asked: 0,
            how: Asked::Never,
        };
        bytes.div_ceil(GRAIN) as usize
    ]
}

trait Span: Copy {
    fn len(&self) -> usize;
    fn part(self, skip: usize, len: usize) -> Self;
}

impl Span for (usize, u32, u64) {
    fn len(&self) -> usize {
        self.0
    }

    fn part(self, skip: usize, len: usize) -> Self {
        (len, self.1, self.2 + skip as u64)
    }
}

impl Span for (usize, u32) {
    fn len(&self) -> usize {
        self.0
    }

    fn part(self, _: usize, len: usize) -> Self {
        (len, self.1)
    }
}

fn overlapping<V: Span>(map: &BTreeMap<usize, V>, at: usize, end: usize) -> impl Iterator<Item = (usize, V)> + '_ {
    let end = end.max(at);
    let first = map.range(..at).next_back().filter(move |(start, v)| at < end && start.saturating_add(v.len()) > at);
    first.into_iter().chain(map.range(at..end)).map(|(&start, &v)| (start, v))
}

struct Cut<V> {
    start: usize,
    from: usize,
    to: usize,
    was: V,
    left: u64,
}

fn cut<V: Span>(map: &mut BTreeMap<usize, V>, at: usize, end: usize) -> Vec<Cut<V>> {
    let hit: Vec<(usize, V)> = overlapping(map, at, end).collect();
    hit.into_iter()
        .map(|(start, was)| {
            map.remove(&start);
            let stop = start.saturating_add(was.len());
            let mut left = 0;
            if start < at {
                map.insert(start, was.part(0, at - start));
                left += 1;
            }
            if stop > end {
                map.insert(end, was.part(end - start, stop - end));
                left += 1;
            }
            Cut { start, from: start.max(at), to: stop.min(end), was, left }
        })
        .collect()
}

type ViewMap = BTreeMap<usize, (usize, u32, u64)>;

fn views_over(views: &ViewMap, at: usize, end: usize) -> impl Iterator<Item = (usize, usize, u32, u64)> + '_ {
    overlapping(views, at, end).map(move |(start, (len, id, offset))| {
        let (lo, hi) = (start.max(at), (start + len).min(end));
        (lo, hi, id, offset + (lo - start) as u64)
    })
}

#[track_caller]
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

struct State {
    pools: Vec<Option<Pool>>,
    views: ViewMap,
    spans: BTreeMap<usize, usize>,
    seq: u64,
    changed: VecDeque<(u64, usize, usize)>,
    kept: BTreeMap<usize, KeptCpu>,
}

#[derive(Debug)]
struct KeptCpu {
    len: usize,
    memory: u64,
    offset: u64,
    /// The pools the CPU's view of the range shows, each pinned by one count of `views` until
    /// [`restore_gpu_identity`], so a title unmap cannot free them under the redirect.
    pools: Vec<u32>,
    shown: bool,
    broken: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeepCpuRefusal {
    Misaligned,
    Outside,
    NoMemory,
    NotShown,
    Overlap,
}

const CHANGES: usize = 1 << 16;

impl State {
    fn add(&mut self, pool: Pool) -> u32 {
        let id = self.pools.iter().position(Option::is_none).unwrap_or(self.pools.len());
        if id == self.pools.len() {
            self.pools.push(Some(pool));
        } else {
            self.pools[id] = Some(pool);
        }
        id as u32
    }

    fn plain(&self, id: u32) -> bool {
        self.pools.get(id as usize).and_then(Option::as_ref).is_some_and(Pool::plain)
    }

    fn touched(&mut self, at: usize, len: usize) {
        self.seq += 1;
        if self.changed.len() == CHANGES {
            self.changed.pop_front();
        }
        self.changed.push_back((self.seq, at, len));
        CHANGED.store(self.seq, Ordering::Release);
    }

    fn changed_since(&self, seq: u64) -> Option<Vec<(u64, u64)>> {
        let first = self.changed.front().map_or(self.seq.saturating_add(1), |&(seq, _, _)| seq);
        let skipped = seq.saturating_add(1).checked_sub(first)?;
        let changed = self.changed.iter().skip(skipped as usize);
        let mut changed: Vec<(u64, u64)> = changed.map(|&(_, at, len)| (at as u64, at.saturating_add(len.max(1)) as u64)).collect();
        changed.sort_unstable();
        changed.dedup_by(|next, held| {
            let joins = next.0 <= held.1;
            if joins {
                held.1 = held.1.max(next.1);
            }
            joins
        });
        Some(changed)
    }

    fn pins(&mut self, id: u32, gained: u64, lost: u64) -> Option<Pool> {
        let slot = self.pools.get_mut(id as usize)?;
        let pool = slot.as_mut()?;
        pool.views = (pool.views + gained).saturating_sub(lost);
        if pool.dead && pool.views == 0 { slot.take() } else { None }
    }
}

struct Um {
    refs: bool,
    ctx: &'static crate::vk::VkContext,
    gives: bool,
    door: &'static crate::vk::provider::Provider,
    ram: Option<u32>,
    /// The card's own memory that pools are placed in and budgeted against.
    vram: Option<u32>,
    /// The card's own memory that the CPU maps through Vulkan; `vram` too unless resizable BAR is off on a driver
    /// that moves pages itself.
    vram_mapped: Option<u32>,
    anchor: u64,
    provider: ProviderFacts,
    identity: (Vec<(u64, u64)>, u32),
    addressed: Vec<u64>,
    state: Mutex<State>,
}

unsafe impl Send for Um {}
unsafe impl Sync for Um {}

/// The card's address of title address 0: [`crate::vk::host::TitleMemory::card_base`] of the provider, stored once
/// by `load` before any title memory exists. Zero, its value before then, is identity.
static CARD_BASE: AtomicU64 = AtomicU64::new(0);

/// Null stays null, so a zero address keeps meaning "none".
#[inline]
pub fn to_gpu_va(va: u64) -> u64 {
    card_address(CARD_BASE.load(Ordering::Relaxed), va)
}

#[inline]
const fn card_address(base: u64, va: u64) -> u64 {
    if va == 0 { 0 } else { va.wrapping_add(base) }
}

/// Bytes of pages of ours that no pool in `state.pools` holds while the kernel may, per origin (as
/// [`ORIGINS`] lists them), in RAM (`[0]`) or asked for the card (`[1]`) (#1741):
/// - a pool being made: the driver makes every page, a buffer the kernel counts, before
///   `state.pools` holds the pool (the title's 6236 MiB pool of physical pages took up to 2 s on
///   an RX 7800 XT), and [`pool_to_card`]'s card copy before the swap;
/// - the pages [`pool_to_card`] swapped out, until they are given back.
///
/// Changed under the state lock where a pool goes in or its pages out, so [`accounts`] finds the
/// bytes in one place.
static UNPOOLED: [[AtomicU64; 2]; ORIGINS.len()] = [const { [const { AtomicU64::new(0) }; 2] }; ORIGINS.len()];
static STORES: Mutex<BTreeMap<binds::Name, pengvin_linux::mem::Store>> = Mutex::new(BTreeMap::new());

#[track_caller]
fn stores() -> MutexGuard<'static, BTreeMap<binds::Name, pengvin_linux::mem::Store>> {
    lock(&STORES)
}

const PAGES: usize = 1 << 21;
static USED: [AtomicU64; PAGES / 64] = [const { AtomicU64::new(0) }; PAGES / 64];
/// What the title asked of its memory, range by range: write-combined or write-back, and whether as the graphics heap (`XMemVirtualAlloc` flags `0x27`).
/// A later ask over a range replaces the earlier one there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AskedRange {
    len: usize,
    combined: bool,
    heap: bool,
}

impl Span for AskedRange {
    fn len(&self) -> usize {
        self.len
    }

    fn part(self, _: usize, len: usize) -> Self {
        AskedRange { len, ..self }
    }
}

#[derive(Default)]
struct Requested(BTreeMap<usize, AskedRange>);

impl Requested {
    fn ask(&mut self, at: usize, len: usize, combined: bool, heap: bool) {
        let end = at.saturating_add(len);
        cut(&mut self.0, at, end);
        if end != at {
            self.0.insert(at, AskedRange { len, combined, heap });
        }
    }

    fn parameter_arena(&self, rdna: Rdna, device_type: ash::vk::PhysicalDeviceType) -> Option<usize> {
        // Integrated GPUs can share the same RDNA generation, but use system memory.
        if device_type != ash::vk::PhysicalDeviceType::DISCRETE_GPU
            || !matches!(rdna, Rdna::Rdna2 | Rdna::Rdna3 | Rdna::Rdna4)
        {
            return None;
        }
        self.graphics_arena()
    }

    fn graphics_arena(&self) -> Option<usize> {
        // Match the complete graphics reservation. Unrelated pools can have the same size.
        self.0.iter().find_map(|(&base, range)| {
            if !range.heap || range.len != 10 << 20 {
                return None;
            }
            let mut at = base + range.len;
            for mib in [1, 27, 47, 100] {
                let part = self.0.get(&at)?;
                if !part.heap || part.len != mib << 20 {
                    return None;
                }
                at += part.len;
            }
            Some(at - (100 << 20))
        })
    }

    fn ranges(&self, which: impl Fn(&AskedRange) -> bool) -> Vec<(u64, u64)> {
        self.0
            .iter()
            .filter(|&(_, range)| which(range))
            .map(|(&at, range)| (at as u64, at.saturating_add(range.len) as u64))
            .collect()
    }
}

static ASKED: Mutex<Requested> = Mutex::new(Requested(BTreeMap::new()));

pub fn asked(at: usize, len: usize, combined: bool, heap: bool) {
    lock(&ASKED).ask(at, len, combined, heap);
}

pub fn forget_asked(range: std::ops::Range<usize>) {
    cut(&mut lock(&ASKED).0, range.start, range.end);
}

pub(crate) fn asked_write_back(range: &std::ops::Range<usize>) -> bool {
    lock(&ASKED).0.get(&range.start).is_some_and(|ask| ask.len == range.len() && !ask.combined && !ask.heap)
}

pub(crate) fn asked_combined() -> Vec<(u64, u64)> {
    lock(&ASKED).ranges(|range| range.combined)
}

// The title backs the two arenas first, then a 10 MiB CPU mirror, then
// 28 MiB of descriptor tables. Pools of their own align the arenas and the
// tables to the card's 2 MiB pages, without changing title page numbers.
pub fn graphics_heap_parts(bytes: usize) -> [usize; 3] {
    if bytes == 185 << 20 && get().and_then(Um::graphics_parameters).is_some() {
        [47 << 20, 100 << 20, 38 << 20]
    } else {
        [bytes, 0, 0]
    }
}

pub fn asked_heap() -> Vec<(u64, u64)> {
    lock(&ASKED).ranges(|range| range.heap)
}

const TIGHT_GTT: u64 = 12 << 30;

fn tight_ram_side(um: &Um) -> bool {
    static TIGHT: OnceLock<bool> = OnceLock::new();
    *TIGHT.get_or_init(|| {
        if um.ctx.properties.device_type == ash::vk::PhysicalDeviceType::INTEGRATED_GPU {
            return true;
        }
        um.ctx
            .host()
            .pci_pdev
            .as_deref()
            .and_then(crate::d3d12x::accounts::card_dir)
            .and_then(|dir| std::fs::read_to_string(dir.join("mem_info_gtt_total")).ok())
            .and_then(|text| text.trim().parse::<u64>().ok())
            .is_some_and(|gtt| gtt != 0 && gtt <= TIGHT_GTT)
    })
}

fn may_share_ram() -> bool {
    get().is_none_or(tight_ram_side)
}

pub fn cpu_only(at: usize, len: usize) -> bool {
    let held = crate::cpu_only::REGISTRY.add(at, len);
    if !held && may_share_ram() {
        crate::cpu_only::leave_unheld(at, len);
    }
    held
}

pub fn cpu_only_unheld_gone(at: usize, len: usize) {
    if may_share_ram() {
        crate::cpu_only::drop_unheld(at, len);
    }
}

pub fn cpu_only_holds(at: usize, len: usize) -> bool {
    crate::cpu_only::REGISTRY.holds(at, len)
}

/// Whether `[at, at + len)` is exactly one [`cpu_only`] reservation, as it stands registered now.
pub fn cpu_only_is(at: usize, len: usize) -> bool {
    crate::cpu_only::REGISTRY.is(at, len)
}

/// Whether any byte of `[at, at + len)` (at least one byte) touches a [`cpu_only`] reservation.
pub fn cpu_only_touches(at: usize, len: usize) -> bool {
    crate::cpu_only::REGISTRY.touches(at, len)
}

pub fn cpu_only_gone(at: usize, len: usize, why: &str) {
    if len == 0 || !crate::cpu_only::REGISTRY.touches(at, len) {
        return;
    }
    // Under the state lock, as mappings decide (`cpu_only`): a mapping after this reveals itself.
    let state = get().map(Um::state);
    let gone = crate::cpu_only::REGISTRY.carve(at, len);
    let mut shown = 0;
    if let Some(state) = &state {
        for (start, bytes) in gone.iter().flat_map(|&(start, bytes)| runs_of(start, bytes, true)) {
            shown += bytes;
            for entry in title_entries(state, start, bytes) {
                WAITING.stage(entry, binds::Order::Next, None);
            }
        }
    }
    drop(state);
    let mb = shown >> 20;
    for &(start, bytes) in &gone {
        tracing::warn!(
            at = format_args!("{start:#x}"),
            mb = bytes >> 20,
            shown_mb = mb,
            why,
            "title memory asked for without GPU access is shown to the card from now on"
        );
    }
    flush_pending_reveals();
}

pub fn cpu_only_released(at: usize, len: usize) {
    if len != 0 && crate::cpu_only::REGISTRY.touches(at, len) {
        let _state = get().map(Um::state);
        let _ = crate::cpu_only::REGISTRY.carve(at, len);
    }
}

pub fn mapped(at: usize, len: usize) -> bool {
    pengvin_linux::mem::shown(at, len)
}

static REFUSED: AtomicBool = AtomicBool::new(false);

fn pages(at: usize, len: usize) -> std::ops::Range<usize> {
    (at >> 16)..(at.saturating_add(len).saturating_add(K64 - 1) >> 16).min(PAGES)
}

fn mark(map: &[AtomicU64], at: usize, len: usize, on: bool) {
    for page in pages(at, len) {
        let bit = 1u64 << (page % 64);
        if on {
            map[page / 64].fetch_or(bit, Ordering::Release);
        } else {
            map[page / 64].fetch_and(!bit, Ordering::Release);
        }
    }
}

fn any_marked(map: &[AtomicU64], at: usize, len: usize) -> bool {
    let range = pages(at, len.max(1));
    if range.is_empty() {
        return false;
    }
    (range.start / 64..range.end.div_ceil(64)).any(|word| {
        let base = word * 64;
        let lo = range.start.saturating_sub(base);
        let hi = (range.end - base).min(64);
        map[word].load(Ordering::Acquire) & (u64::MAX << lo) & (u64::MAX >> (64 - hi)) != 0
    })
}

fn all_marked(map: &[AtomicU64], at: usize, len: usize) -> bool {
    let range = pages(at, len.max(1));
    let (first, end) = (range.start, range.end);
    if first >= end {
        return true;
    }
    let first_word = first / 64;
    let last_word = (end - 1) / 64;
    if first_word == last_word {
        let lo = first - first_word * 64;
        let hi = end - first_word * 64;
        let mask = (u64::MAX << lo) & (u64::MAX >> (64 - hi));
        return map[first_word].load(Ordering::Acquire) & mask == mask;
    }
    for (offset, word) in map[first_word..=last_word].iter().enumerate() {
        let base = (first_word + offset) * 64;
        let lo = first.saturating_sub(base);
        let hi = (end - base).min(64);
        let mask = (u64::MAX << lo) & (u64::MAX >> (64 - hi));
        if word.load(Ordering::Acquire) & mask != mask {
            return false;
        }
    }
    true
}

fn shown_pages(at: usize, len: usize) -> impl Iterator<Item = bool> {
    pages(at, len.max(1)).map(|page| pengvin_linux::mem::shown_any(page << 16, K64))
}

fn inside(at: usize, len: usize) -> bool {
    at >= SPACE.0 && at.checked_add(len.max(1)).is_some_and(|end| end <= SPACE.1)
}

pub fn own(bytes: usize, card: bool, origin: Origin) -> Option<usize> {
    own_leaving(None, bytes, card, !card, 0, origin)
}

pub(crate) fn own_leaving_reserve(bytes: usize) -> Option<usize> {
    own_leaving(None, bytes, true, false, card_reserve(), Origin::Images)
}

/// Memory of ours below 4 GiB that the card reads and the CPU only writes: on the card when it has room past twice the driver's headroom, else in RAM.
/// Its 2 MiB pages are residency's after.
pub fn own_low_card(bytes: usize) -> Option<usize> {
    own_leaving(None, bytes, true, true, card_reserve(), Origin::Ours)
}

/// Whether `memory` holds the title's addresses up to `end`.
fn holds_title(memory: crate::vk::host::TitleMemory, end: usize) -> bool {
    memory.holds(SPACE.0 as u64, end.saturating_sub(SPACE.0) as u64)
}

pub fn own_at(at: usize, bytes: usize) -> Option<usize> {
    let bytes = bytes.checked_next_multiple_of(CELL)?;
    if bytes == 0 || !at.is_multiple_of(CELL) || !inside(at, bytes) {
        return None;
    }
    if let Some(window) = host_window() {
        if at < window.heaps.end && at + bytes > window.floor {
            return None;
        }
        get()?.door.arena()?.buffers().place(at as u64, bytes as u64).ok()?;
    }
    own_leaving(Some(at), bytes, false, true, 0, Origin::Ours)
}

const REACH: usize = 0xE000_0000;

fn allocate(at: Option<usize>, low: bool, bytes: usize, kind: mem::VIRTUAL_ALLOCATION_TYPE, protect: u32) -> usize {
    let (lowest, highest) = if low { (SPACE.0, REACH) } else { (REACH, space_end()) };
    let mut requirements = mem::MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: (highest - 1) as *mut c_void,
        Alignment: CELL,
    };
    let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    let (address, parameters, count) = match at {
        Some(at) => (at as *mut c_void, std::ptr::null_mut(), 0),
        None => (std::ptr::null_mut(), &raw mut parameter, 1),
    };
    unsafe { mem::VirtualAlloc2(mem::GetCurrentProcess(), address, bytes, kind, protect, parameters, count) as usize }
}

/// `low`: below 4 GiB, where a 32-bit address reaches it.
fn own_leaving(placed: Option<usize>, bytes: usize, card: bool, low: bool, spare: u64, origin: Origin) -> Option<usize> {
    get()?;
    let bytes = bytes.next_multiple_of(CELL);
    let at = allocate(placed, low, bytes, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
    if at == 0 || placed.is_some_and(|asked| asked != at) {
        return None;
    }
    let pool = {
        let _pooling = pengvin_probe::span!("unified memory: the driver makes a pool of pages");
        pool_leaving(bytes as u64, card, card, spare, origin)
    };
    let Some((id, _)) = pool else {
        unsafe { mem::VirtualFree(at as *mut c_void, 0, mem::MEM_RELEASE) };
        return None;
    };
    if !map_with(id, 0, bytes, at, Access::ReadWrite, true, MapMode::Private) {
        pool_gone(id);
        unsafe { mem::VirtualFree(at as *mut c_void, 0, mem::MEM_RELEASE) };
        return None;
    }
    span(at, bytes);
    Some(at)
}

fn card_reserve() -> u64 {
    let Some(kind) = get().and_then(|um| um.vram) else {
        return 0;
    };
    crate::vk::VkContext::global()
        .map(|ctx| {
            let headroom =
                ctx.heap_headroom(ctx.memory_properties.memoryTypes[kind as usize].heapIndex);
            KEEP_FREE
                .load(Ordering::Relaxed)
                .saturating_sub(headroom)
                .max(headroom)
        })
        .unwrap_or(0)
}

pub fn disown(at: usize) {
    let Some(um) = get() else {
        return;
    };
    let Some((len, id, _)) = um.state().views.get(&at).copied() else {
        return;
    };
    unmap(at, len, false, true);
    pool_gone(id);
    span_gone(at);
    unsafe { mem::VirtualFree(at as *mut c_void, 0, mem::MEM_RELEASE) };
}

/// The least of the card's own memory the CPU must reach (resizable BAR) for title memory to live on the card.
/// The launcher warns below it too, so the two agree on what "resizable BAR off" means. Under 4 GiB because a 4 GB
/// card reached in full reports less: 4080 MiB on an RX 6400.
pub const CARD_REACH_MIN: u64 = 3840 << 20;

static CARD_UNREACHED: AtomicBool = AtomicBool::new(false);

/// Whether the CPU reached too little of the card's memory, so title memory stays in RAM.
pub fn card_unreached() -> bool {
    CARD_UNREACHED.load(Ordering::Relaxed)
}

/// Whether the card holds memory the CPU does not reach past `reached`: a small BAR on a discrete card,
/// never an integrated one whose whole carve-out the CPU reaches.
fn unreached(reached: u64, memory: &crate::vk::ffi::VkPhysicalDeviceMemoryProperties) -> bool {
    let local = memory.memoryHeaps[..memory.memoryHeapCount as usize]
        .iter()
        .filter(|heap| heap.flags & crate::vk::ffi::VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0)
        .map(|heap| heap.size)
        .max()
        .unwrap_or(0);
    local > reached
}

pub(crate) fn card_memory_vk(memory: &crate::vk::ffi::VkPhysicalDeviceMemoryProperties) -> Option<u32> {
    let kinds = &memory.memoryTypes[..memory.memoryTypeCount as usize];
    let kind = kinds
        .iter()
        .position(|k| k.propertyFlags == DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT)?;
    let reached = memory.memoryHeaps[kinds[kind].heapIndex as usize].size;
    if reached < CARD_REACH_MIN {
        CARD_UNREACHED.store(unreached(reached, memory), Ordering::Relaxed);
        tracing::warn!(
            mb = reached >> 20,
            "unified memory: the CPU reaches too little of the card's own memory (resizable BAR off); title memory stays in RAM"
        );
        return None;
    }
    Some(kind as u32)
}

/// The card's own memory without host access, in its largest heap: where a driver that places and moves pages
/// itself puts them when the CPU reaches too little of the card for `card_memory_vk`.
fn card_heap_vk(memory: &crate::vk::ffi::VkPhysicalDeviceMemoryProperties) -> Option<u32> {
    let heaps = &memory.memoryHeaps[..memory.memoryHeapCount as usize];
    memory.memoryTypes[..memory.memoryTypeCount as usize]
        .iter()
        .enumerate()
        .filter(|(_, k)| k.propertyFlags == DEVICE_LOCAL)
        .filter_map(|(kind, k)| Some((kind, heaps.get(k.heapIndex as usize)?)))
        .filter(|(_, heap)| heap.flags & crate::vk::ffi::VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0)
        .max_by_key(|(_, heap)| heap.size)
        .map(|(kind, _)| kind as u32)
}

fn load() -> Result<Um, String> {
    // Nothing else may map where the driver maps title pages with MAP_FIXED; `main` claims the space first, this covers tests and other binaries.
    pengvin_linux::mem::hold(pengvin_linux::mem::SPACE).map_err(|why| format!("the title's addresses are not ours: {why}"))?;
    let ctx = crate::vk::VkContext::global().map_err(|e| e.to_string())?;
    let name = ctx.device_name.clone();
    let provider = ctx.host().provider;
    let memory = ctx.host().title_memory();
    let shows = provider.shows_device_memory;
    let kinds = &ctx.memory_properties.memoryTypes[..ctx.memory_properties.memoryTypeCount as usize];
    let ram = kinds.iter().position(|k| k.propertyFlags == HOST_VISIBLE | HOST_COHERENT | HOST_CACHED).filter(|_| shows);
    if shows && ram.is_none() {
        return Err(format!("{name}: no cached host-visible memory type"));
    }
    let vram_mapped = if memory.pools_on_card() { card_memory_vk(&ctx.memory_properties) } else { None };

    let door = ctx.title_provider().map_err(|why| match why {
        crate::vk::host::Refusal::NoEntry { .. } => why.to_string(),
        _ => format!("{name}: {why}"),
    })?;

    // With heaps read from RAM the title's memory stops at the window's floor, and the arena may
    // end a page short of the whole space.
    let end = space_end();
    if !holds_title(memory, end) {
        return Err(format!(
            "{name}: the arena ({memory:?}) does not hold the title's addresses [{:#x}, {end:#x})",
            SPACE.0
        ));
    }

    // A driver that moves pages itself maps them for the CPU on its own, through the BAR as far as it reaches; only
    // what we map through Vulkan needs the card reached in full.
    let vram = vram_mapped.or_else(|| {
        let kind = (memory.pools_on_card() && door.ordered_moves() && card_unreached())
            .then(|| card_heap_vk(&ctx.memory_properties))
            .flatten()?;
        tracing::info!(kind, "unified memory: title pages may live on the card, the driver maps them through the small BAR; what we map ourselves stays in RAM");
        Some(kind)
    });
    let ram_in_l2 = nvk::keep_ram_in_l2(ctx, door);
    if ctx.driver_id == crate::vk::ffi::VK_DRIVER_ID_MESA_NVK {
        crate::vk::report_ram_in_l2(ram_in_l2);
    }
    let mut um = Um {
        refs: nvk::keep_refs(ctx, door),
        ctx,
        gives: matches!(door, crate::vk::provider::Provider::Driver(_)) && ctx.um_caps().give_pages,
        door,
        ram: ram.map(|kind| kind as u32),
        vram,
        vram_mapped,
        anchor: 0,
        provider,
        identity: (Vec::new(), 0),
        addressed: Vec::new(),
        state: Mutex::new(State {
            pools: Vec::new(),
            views: ViewMap::new(),
            spans: BTreeMap::new(),
            seq: 0,
            changed: VecDeque::new(),
            kept: BTreeMap::new(),
        }),
    };
    if shows {
        let (anchor, window) = um
            .ram
            .and_then(|kind| um.memory_of(K64 as u64, kind, crate::footprint::Site::UmPool))
            .ok_or(format!("{name}: no exportable host memory"))?;
        um.anchor = anchor;
        match probe_view(binds::Name::Memory(anchor), 0, window, 0x756e_6966_6965_6421) {
            None => return Err("no 64 KiB of address space for the probe".into()),
            Some(false) => return Err(format!("{name}: the driver does not show its memory at an address of ours")),
            Some(true) => {}
        }
    }
    let mut local = 0;
    if matches!(ctx.host().shader_facts.nvk_shader_version, 5..=7) {
        use pengvin_linux::mem::{Owner, Place, reserve};
        if let Ok(at) = reserve(Place::At(0xff00_0000), 16 << 20, CELL, Owner::Ours) {
            local = at;
        }
    }
    if !um.change(PageAction::Reserve { at: SPACE.0 as u64 }, local as u64, (end - SPACE.0) as u64) {
        if local != 0 {
            let _ = pengvin_linux::mem::release(local);
        }
        return Err(format!(
            "{name}: the driver does not map title memory at the title's own addresses on the card"
        ));
    }
    if !um.pages_shown_in_place() {
        return Err(format!(
            "{name}: the driver does not show a title page from inside a pool's 2 MiB buffer"
        ));
    }
    if shows {
        let (windows, kind) = identity_memory(ctx, door, um.ram)
            .ok_or_else(|| format!("{name}: no memory to bind objects at title addresses"))?;
        um.addressed = address_buffers(ctx, &windows)
            .map_err(|why| format!("{name}: title addresses are not buffer device addresses: {why}"))?;
        um.identity = (windows, kind);
    }
    CARD_BASE.store(memory.card_base(), Ordering::Relaxed);
    tracing::info!(
        ram = um.ram,
        vram = ?vram,
        budget_mb = ?vram.and_then(|kind| ctx.heap_budget(ctx.memory_properties.memoryTypes[kind as usize].heapIndex)).map(|(b, u)| (b >> 20, u >> 20)),
        ?memory,
        local_window = local,
        reuse_tables = um.refs,
        ram_in_l2,
        "unified memory: title VA [4 MiB, 128 GiB) bound to single VkContext VkDevice"
    );
    Ok(um)
}

pub(crate) fn pool_pages(
    from: crate::vk::provider::PagesFrom,
    bytes: u64,
    grain: u64,
    described: &[crate::vk::ffi::VkUnifiedMemoryPagePENGVIN],
) -> pengvin_linux::mem::Pages {
    pengvin_linux::mem::Pages {
        kind: if from.card { pengvin_linux::mem::Kind::Card } else { pengvin_linux::mem::Kind::Ram },
        fd: from.fd,
        ours: false,
        bytes: bytes as usize,
        grain: grain as usize,
        offsets: described.iter().map(|page| (page.present != 0).then_some(page.mapOffset)).collect(),
        whole: from.card,
        window: true,
        homed: false,
    }
}

static UM: OnceLock<Result<Um, String>> = OnceLock::new();

fn loaded() -> &'static Result<Um, String> {
    static RESIDENCY: Once = Once::new();
    let um = UM.get_or_init(load);
    if um.is_ok() {
        RESIDENCY.call_once(|| {
            if let Err(why) = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Io, "title memory residency", 0, || {
                crate::topology::pin_background_worker();
                pengvin_linux::thread::lower_current(10);
                residency();
            })
            {
                tracing::warn!(%why, "unified memory: no residency thread; title memory stays where it is first placed");
            }
            let _ = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "code residency", 0, || {
                crate::topology::pin_background_worker();
                while pengvin_linux::mem::touch_own_code().is_ok() {
                    std::thread::sleep(CODE_RESIDENCY_PERIOD);
                }
            });
        });
    }
    um
}

fn get() -> Option<&'static Um> {
    loaded().as_ref().ok()
}

fn initialized() -> Option<&'static Um> {
    UM.get()?.as_ref().ok()
}

pub fn nvidia_fault(address: Option<u64>) -> Option<String> {
    let um = initialized()?;
    if um.ctx.driver_id != crate::vk::ffi::VK_DRIVER_ID_NVIDIA_PROPRIETARY {
        return None;
    }
    let arena = um.door.arena()?;
    let mode = if shared() { "shared" } else if host_window().is_some() { "copied with imported heaps" } else { "copied" };
    let start = arena.base() + arena.origin();
    let end = arena.base() + arena.span();
    let title = format!("title memory: {mode}, arena {start:#x}..{end:#x}");
    let Some(address) = address else { return Some(title) };
    if !(start..end).contains(&address) {
        return Some(format!("{title}, reported address outside the arena"));
    }
    let at = address - arena.base();
    Some(format!("{title}, title address {at:#x}, {}", arena.describe_page(at)))
}

pub fn up() -> bool {
    get().is_some()
}

pub fn keeps_written_buffers() -> bool {
    initialized().is_some_and(|um| um.ctx.host().keeps_written_buffers) && WRITTEN_ON_CARD.on()
}

fn probe_view(name: binds::Name, offset: u64, cpu: usize, mark: u64) -> Option<bool> {
    let at = unsafe { mem::VirtualAlloc(std::ptr::null(), K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) };
    if at.is_null() {
        return None;
    }
    let shown = show(name, offset, K64, at as usize, Access::ReadWrite)
        && unsafe {
            ((cpu + offset as usize) as *mut u64).write_volatile(mark);
            (at as *const u64).read_volatile() == mark
        };
    hide(at as usize, K64);
    unsafe { mem::VirtualFree(at, 0, mem::MEM_RELEASE) };
    Some(shown)
}

/// The pools that live once in card memory: each whole in its window, and lent from its spots to title addresses.
/// The CPU can have a page at one of them. Others that show it have the store's page, which the card never sees:
/// the title does that with a page that stands in for what it has not loaded.
#[derive(Default)]
struct Homes {
    /// Where each pool's pages wait while no title address has them.
    spots: BTreeMap<binds::Name, usize>,
    /// The runs moved to title addresses, as `(len, 0, spot)`.
    shown: ViewMap,
    /// The spots whose page is moved.
    away: HashSet<usize>,
}

/// [`far::move_units`], told where the kernel refuses.
fn move_pages(from: usize, to: usize, len: usize) -> usize {
    let moved = far::move_units(from, to, len);
    if moved != len {
        static TIMES: AtomicU64 = AtomicU64::new(0);
        if (TIMES.fetch_add(1, Ordering::Relaxed) + 1).is_power_of_two() {
            tracing::error!("unified memory: the kernel does not move a card page");
        }
    }
    moved
}

impl Homes {
    /// Moves the card pages of `[spot, spot + len)` over `at`, but those that are away. `false` where one stays.
    fn give(&mut self, spot: usize, at: usize, len: usize) -> bool {
        let pages: Vec<_> = (0..len).step_by(K64).filter(|&page| !self.away.contains(&(spot + page))).collect();
        pages.chunk_by(|a, b| a + K64 == *b).all(|run| {
            let (from, to, bytes) = (spot + run[0], at + run[0], run.len() * K64);
            let moved = move_pages(from, to, bytes);
            self.lend(from, to, moved);
            moved == bytes
        })
    }

    /// Notes that `[spot, spot + len)` is at `at`.
    fn lend(&mut self, spot: usize, at: usize, len: usize) {
        if len != 0 {
            far::lent(spot, at, len);
            self.shown.insert(at, (len, 0, spot as u64));
            self.away.extend((spot..spot + len).step_by(K64));
        }
    }

    /// Takes back what of `[at, at + len)` is shown, leaving those addresses for the table to fill. `false`, with all
    /// of it shown as before, where a page cannot be moved.
    fn lift(&mut self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len);
        let mut lifted = true;
        let runs: Vec<_> = views_over(&self.shown, at, end).collect();
        cut(&mut self.shown, at, end);
        for &(lo, hi, _, spot) in &runs {
            let (spot, bytes) = (spot as usize, hi - lo);
            let away: Vec<_> = (0..bytes).step_by(K64).filter(|&page| far::end(lo + page) != Some(false)).collect();
            (spot..spot + bytes).step_by(K64).for_each(|page| {
                self.away.remove(&page);
            });
            for run in away.chunk_by(|a, b| a + K64 == *b) {
                let (from, to, bytes) = (lo + run[0], spot + run[0], run.len() * K64);
                let moved = move_pages(from, to, bytes);
                // Whole mappings by now, so there is none to split and no reason to refuse.
                if moved != 0 && unsafe { libc::mprotect(to as *mut c_void, moved, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
                    let why = std::io::Error::last_os_error();
                    tracing::error!(%why, "unified memory: a card page cannot be written in its spot");
                }
                self.lend(to + moved, from + moved, bytes - moved);
                lifted &= moved == bytes;
            }
        }
        if !lifted {
            for (lo, hi, _, spot) in runs {
                self.give(spot as usize, lo, hi - lo);
            }
        }
        lifted
    }
}

/// Set by the first pool with a home.
static HOMES: OnceLock<Mutex<Homes>> = OnceLock::new();

fn homes() -> Option<MutexGuard<'static, Homes>> {
    HOMES.get().map(lock)
}

/// Holds off `mem::pin` users of the card pages a show or hide of the range moves.
fn claim_homes(at: usize, len: usize) -> Option<pengvin_linux::mem::Claim> {
    let end = at.saturating_add(len);
    let under: Vec<_> = views_over(&homes()?.shown, at, end).map(|(lo, hi, ..)| lo..hi).collect();
    (!under.is_empty()).then(|| pengvin_linux::mem::claim(&under))
}

/// Brings back the card pages under a range about to be shown or hidden.
fn lift_homes(at: usize, len: usize) -> bool {
    let lifted = homes().is_none_or(|mut homes| homes.lift(at, len));
    if !lifted {
        // What was shown again has lost its write watch.
        pengvin_linux::mem::dirty::remapped(at, len);
    }
    lifted
}

fn show(name: binds::Name, offset: u64, len: usize, at: usize, access: Access) -> bool {
    let Some(store) = stores().get(&name).copied() else {
        return false;
    };
    let mut homes = homes();
    if homes.as_mut().is_some_and(|homes| !homes.lift(at, len)) {
        return false;
    }
    // The table's shown bit waits for the caller, which publishes once the card's part is staged.
    if pengvin_linux::mem::map_unpublished(at, len, store, offset, access).is_err() {
        return false;
    }
    // The GPU-only twin keeps the file's pages: a card page is at one title address.
    if access != Access::None && let Some(homes) = &mut homes
        && let Some(&spots) = homes.spots.get(&name)
        && !homes.give(spots + offset as usize, at, len)
    {
        // The store's page is under what stayed, and the card never sees it.
        if homes.lift(at, len) {
            let _ = pengvin_linux::mem::unmap(at, len);
        }
        return false;
    }
    true
}

fn hide(at: usize, len: usize) -> bool {
    lift_homes(at, len) && pengvin_linux::mem::unmap(at, len).is_ok()
}

impl Um {
    #[track_caller]
    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    fn made(&self, bytes: u64, card: bool, paged: bool) -> Option<(binds::Name, usize)> {
        if paged {
            return self.paged(bytes, card);
        }
        let kind = if card { self.vram_mapped } else { self.ram }?;
        self.memory_of(bytes, kind, crate::footprint::Site::UmPool).map(|(memory, cpu)| (binds::Name::Memory(memory), cpu))
    }

    fn ram_side_full(&self, bytes: u64, spare: u64, origin: Origin) -> bool {
        let Some(kind) = self.vram else {
            return false;
        };
        if crate::d3d12x::accounts::ram_side_budget().ram_side_last_room() >= bytes as i64 {
            return false;
        }
        let fits = self.ctx.device_local_fits(kind, bytes.saturating_add(spare));
        if fits {
            static TURNED: [AtomicU64; ORIGINS.len()] = [const { AtomicU64::new(0) }; ORIGINS.len()];
            let times = TURNED[origin_index(origin)].fetch_add(1, Ordering::Relaxed) + 1;
            if times.is_power_of_two() {
                tracing::info!(
                    mb = bytes >> 20,
                    whose = ?origin,
                    times,
                    "unified memory: a pool meant for RAM starts on the card, the kernel's RAM side for the card is near its cap"
                );
            }
        }
        fits
    }

    fn pages_shown_in_place(&self) -> bool {
        let Some((name, cpu)) = self.paged(2 * GRAIN, false) else {
            return false;
        };
        let shown = probe_view(name, GRAIN - K64 as u64, cpu, 0x7061_6765_696e_706c) == Some(true);
        self.free(name);
        shown
    }

    fn backing_grain(&self, card: bool) -> u64 {
        static ROOMY: OnceLock<bool> = OnceLock::new();
        let gtt = !card
            && self.ctx.driver_id == crate::vk::ffi::VK_DRIVER_ID_MESA_RADV
            && matches!(self.door, crate::vk::provider::Provider::Driver(_));
        if gtt && *ROOMY.get_or_init(|| pengvin_linux::mem::most_maps().is_some_and(|most| most >= ROOMY_MAPS)) {
            GTT_PAGE
        } else {
            GRAIN
        }
    }

    fn paged(&self, bytes: u64, card: bool) -> Option<(binds::Name, usize)> {
        use crate::vk::ffi::{VK_SUCCESS, VkUnifiedMemoryPagePENGVIN};
        let mut name = 0u64;
        let grain = self.backing_grain(card);
        let made = self.door.make_pages(grain, bytes, card, &mut name);
        if made != VK_SUCCESS || name == 0 {
            tracing::warn!(mb = bytes >> 20, card, result = made, "unified memory: the driver gave no pool of pages");
            return None;
        }
        let count = bytes.div_ceil(grain) as usize;
        let mut described = vec![VkUnifiedMemoryPagePENGVIN::default(); count];
        let got = self.door.pages(name, 0, &mut described);
        let home = self.door.card_home(name);
        let store = self.door.pages_from(name).filter(|_| got == VK_SUCCESS).map(|from| {
            pengvin_linux::mem::store(pengvin_linux::mem::Pages { homed: home.is_some(), ..pool_pages(from, bytes, grain, &described) })
        });
        let cpu = match store {
            // A homed pool is written by page number into the card, not into its file.
            Some(Ok(store)) => home.map(|home| home.window).or_else(|| pengvin_linux::mem::window(store)).map(|cpu| (store, cpu)),
            _ => None,
        };
        let Some((store, cpu)) = cpu else {
            tracing::warn!(mb = bytes >> 20, card, result = got, store = ?store, "unified memory: a pool of pages the table could not map");
            let mut bound = 0u32;
            self.door.free_pages(name, &mut bound);
            return None;
        };
        stores().insert(binds::Name::Pool(name), store);
        self.door.stored(name, store);
        if let Some(home) = home {
            lock(HOMES.get_or_init(Mutex::default)).spots.insert(binds::Name::Pool(name), home.spots);
            tracing::debug!(mb = bytes >> 20, "unified memory: a pool lives once, in card memory");
        }
        Some((binds::Name::Pool(name), cpu))
    }

    fn free(&self, name: binds::Name) {
        let store = stores().remove(&name);
        if let Some(store) = store
            && let Err(why) = pengvin_linux::mem::close(store)
        {
            tracing::error!(?name, %why, "unified memory: memory is freed while the table still shows it; kept");
            stores().insert(name, store);
            return;
        }
        // `close` refuses while the title shows any of it, so no page of a home is away here.
        if let Some(mut homes) = homes() {
            homes.spots.remove(&name);
        }
        match name {
            binds::Name::Pool(pool) => {
                let mut bound = 0u32;
                let freed = self.door.free_pages(pool, &mut bound);
                if freed != crate::vk::ffi::VK_SUCCESS {
                    tracing::error!(pool = format_args!("{pool:#x}"), result = freed, page = bound, "unified memory: the driver did not free a pool of pages");
                }
            }
            binds::Name::Memory(memory) => unsafe { (self.ctx.dev.free_memory)(self.ctx.device, memory, std::ptr::null()) },
            binds::Name::Plain(_) => {}
        }
    }

    fn pages_gone(&self, name: binds::Name, pages: std::ops::Range<usize>) -> bool {
        let Some(store) = stores().get(&name).copied() else {
            return false;
        };
        for page in pages.clone() {
            if pengvin_linux::mem::page_gone(store, page).is_err() {
                self.pages_back(name, pages.start..page);
                return false;
            }
        }
        true
    }

    fn pages_back(&self, name: binds::Name, pages: std::ops::Range<usize>) {
        let Some(store) = stores().get(&name).copied() else {
            return;
        };
        if pages.is_empty() {
            return;
        }
        let pool = name.id();
        let mut described = vec![crate::vk::ffi::VkUnifiedMemoryPagePENGVIN::default(); pages.len()];
        let got = self.door.pages(pool, pages.start as u32, &mut described);
        if got != crate::vk::ffi::VK_SUCCESS {
            tracing::error!(pool = format_args!("{pool:#x}"), result = got, "unified memory: the driver did not say where a pool's pages map");
            return;
        }
        for (page, described) in pages.zip(described) {
            if described.present != 0
                && let Err(why) = pengvin_linux::mem::page_back(store, page, described.mapOffset)
            {
                tracing::error!(pool = format_args!("{pool:#x}"), page, %why, "unified memory: a page made again is not mapped in its pool's window");
            }
        }
    }

    fn stored(&self, memory: u64, bytes: u64, card: bool) -> bool {
        let mut fd = -1;
        let got = self.door.memory_fd(memory, &mut fd);
        if got != crate::vk::ffi::VK_SUCCESS || fd < 0 {
            tracing::warn!(mb = bytes >> 20, result = got, "unified memory: the driver's memory has no descriptor to map it from");
            return false;
        }
        let store = pengvin_linux::mem::store(pengvin_linux::mem::Pages {
            kind: if card { pengvin_linux::mem::Kind::Card } else { pengvin_linux::mem::Kind::Ram },
            fd,
            ours: true,
            bytes: (bytes as usize).next_multiple_of(pengvin_linux::mem::PAGE),
            grain: (bytes as usize).next_power_of_two().max(pengvin_linux::mem::PAGE),
            offsets: vec![Some(0)],
            whole: false,
            window: false,
            homed: false,
        });
        match store {
            Ok(store) => {
                stores().insert(binds::Name::Memory(memory), store);
                true
            }
            Err(why) => {
                tracing::warn!(mb = bytes >> 20, %why, "unified memory: the driver's memory is not a store of the table");
                false
            }
        }
    }

    fn change(&self, action: PageAction, offset: u64, size: u64) -> bool {
        self.door.change(self.anchor, action, offset, size) == crate::vk::ffi::VK_SUCCESS
    }

    fn card_room(&self, kind: Option<u32>, bytes: u64, spare: u64, origin: Origin) -> bool {
        let Some(kind) = kind else {
            return false;
        };
        let need = bytes.saturating_add(spare);
        let mut fits = self.ctx.device_local_fits(kind, need);
        if !fits && WAITING.busy() {
            // Reclaim deferred unmaps and dead VRAM pools (e.g. after a render-target resize)
            // before permanently placing new GPU-hot pools in system RAM.
            flush_pending_reveals();
            fits = self.ctx.device_local_fits(kind, need);
        }
        if !fits
            && let Some(mt) = self.ctx.memory_properties.memoryTypes.get(kind as usize)
            && crate::console_side::trim_heap(mt.heapIndex, true)
        {
            fits = self.ctx.device_local_fits(kind, need);
        }
        if !fits && crate::vk::memory::reclaim_card_spares() {
            fits = self.ctx.device_local_fits(kind, need);
        }
        if !fits && VRAM_RECLAIMER.get().is_some_and(|reclaim| reclaim()) {
            fits = self.ctx.device_local_fits(kind, need);
        }
        if !fits && (shared() || arena::on_nvk()) && GEOMETRY_FIRST.on() && origin != Origin::Images {
            fits = self.into_headroom(kind, need, origin);
        }
        if !fits && origin == Origin::Images && TARGETS_FIRST.on() && arena::on_nvk() {
            fits = self.into_headroom(kind, bytes, origin);
        }
        if !fits {
            static LEFT: [AtomicU64; ORIGINS.len()] = [const { AtomicU64::new(0) }; ORIGINS.len()];
            let times = LEFT[origin_index(origin)].fetch_add(1, Ordering::Relaxed) + 1;
            if times.is_power_of_two() {
                tracing::info!(
                    mb = bytes >> 20,
                    whose = ?origin,
                    times,
                    "unified memory: a pool meant for the card starts in RAM, the card's memory budget is taken"
                );
            }
        }
        fits
    }

    fn into_headroom(&self, kind: u32, need: u64, origin: Origin) -> bool {
        let kept = match origin {
            Origin::TitleCommitted | Origin::TitleResources if arena::on_nvk() => 2,
            Origin::TitleCommitted | Origin::TitleResources => 8,
            Origin::TitlePages => 2,
            Origin::Images if arena::on_nvk() => 2,
            Origin::Images | Origin::Ours => return false,
        };
        let heap = self.ctx.memory_properties.memoryTypes[kind as usize].heapIndex;
        self.ctx.measured_heap(heap).is_some_and(|room| room.free >= need.saturating_add(room.headroom / kept))
    }

    fn card_memory(&self, bytes: u64, origin: Origin, site: crate::footprint::Site) -> Option<(u64, usize)> {
        let kind = self.vram_mapped?;
        if !self.card_room(self.vram_mapped, bytes, 0, origin) {
            return None;
        }
        self.memory_of(bytes, kind, site)
    }

    fn memory_of(&self, bytes: u64, memory_type: u32, site: crate::footprint::Site) -> Option<(u64, usize)> {
        let (memory, window) = self.mapped_memory(bytes, memory_type, site)?;
        if !self.stored(memory, bytes, Some(memory_type) == self.vram_mapped) {
            unsafe { (self.ctx.dev.free_memory)(self.ctx.device, memory, std::ptr::null()) };
            return None;
        }
        Some((memory, window))
    }

    fn mapped_memory(&self, bytes: u64, memory_type: u32, site: crate::footprint::Site) -> Option<(u64, usize)> {
        use crate::vk::ffi::*;
        let export = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
        };
        let info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const export).cast(),
            allocationSize: bytes,
            memoryTypeIndex: memory_type,
        };
        let mut memory = 0u64;
        crate::footprint::site(site);
        let allocated =
            unsafe { (self.ctx.dev.allocate_memory)(self.ctx.device, &info, std::ptr::null(), &mut memory) };
        if allocated != 0 {
            tracing::warn!(
                mb = bytes >> 20,
                memory_type,
                result = allocated,
                "unified memory: the driver gave no memory"
            );
            return None;
        }
        let mut window = std::ptr::null_mut();
        let mapped = unsafe { (self.ctx.dev.map_memory)(self.ctx.device, memory, 0, u64::MAX, 0, &mut window) };
        if mapped != 0 || window.is_null() {
            tracing::warn!(
                mb = bytes >> 20,
                memory_type,
                result = mapped,
                "unified memory: the driver's memory not mapped"
            );
            unsafe { (self.ctx.dev.free_memory)(self.ctx.device, memory, std::ptr::null()) };
            return None;
        }
        Some((memory, window as usize))
    }

    fn bind(&self, batch: &[binds::Bind]) -> Result<(), (usize, i32)> {
        if pengvin_probe::attached() {
            for b in batch {
                let (step, pool) = match b.source {
                    binds::Source::Nothing => (pengvin_probe::facts::PageStep::Hidden, 0),
                    binds::Source::Pages { shadow: binds::Shadow::Zero, name, .. } => (pengvin_probe::facts::PageStep::Zeroed, name.id()),
                    binds::Source::Pages { name, .. } => (pengvin_probe::facts::PageStep::Shown, name.id()),
                };
                pengvin_probe::emit!(Pages { step, address: b.at, pages: b.len.div_ceil(4096), bytes: b.len, pool });
            }
        }
        self.door.bind(batch, &crate::console_side::lanes_stopped)
    }
}

pub fn require() -> Result<(), String> {
    match loaded() {
        Err(why) => Err(refusal(Err(why), Ok(()))),
        Ok(um) => crate::console_side::ready().map_err(|why| refusal(Ok(um.ctx.device_name.as_str()), Err(&why))),
    }
}

fn refusal(loaded: Result<&str, &str>, ready: Result<(), &str>) -> String {
    match (loaded, ready) {
        (Err(why), _) => format!(
            "{why}. The title's memory is not the card's: on a Radeon RX 6000 (RDNA 2), RX 7000 (RDNA 3) or RX 9000 (RDNA 4) with resizable BAR on, the patched RADV (see 'Patched Mesa' in README.md) maps it; on any card, the host's own driver is given it where it has sparse buffers over the title's addresses. Without it the title does not start"
        ),
        (Ok(device), Err(why)) => format!(
            "{device}: {why}. The title's memory is the card's, but this port runs the console's own GPU code on the card and without the d3d12x backend nothing reaches it, so the title does not start"
        ),
        (Ok(device), Ok(())) => format!("{device}: the title's memory and the d3d12x backend are there"),
    }
}

/// Allocates a non-paged, 2 MiB-sized RAM pool backed by a `udmabuf` huge-page memfd
/// (suitable for CPU-hot pools whose GPU side stays pinned via `keep_cpu`, such as the
/// 100 MiB parameter arena). `phase` is the guest virtual address offset within a 2 MiB page
/// so the memfd file offset matches the guest VA phase for 2 MiB PMDs. Falls back to `None`
/// when unsupported or tight on RAM.
pub fn dense_pool(bytes: u64, phase: u64, origin: Origin) -> Option<(u32, usize)> {
    let um = get()?;
    if !um.provider.shows_device_memory
        || um.door.ordered_moves()
        || !um.ctx.extensions.dma_buf
        || um.ram_side_full(bytes, 0, origin)
    {
        return None;
    }
    let (name, cpu) = um.dense_named_pool(bytes, phase)?;
    let mut state = um.state();
    let id = state
        .pools
        .iter()
        .position(|p| p.is_none())
        .unwrap_or(state.pools.len());
    let pool = Some(Pool {
        origin,
        name,
        vram: false,
        bytes,
        views: 0,
        dead: false,
        want_card: false,
        pages: Vec::new(),
        places: Vec::new(),
    });
    if id == state.pools.len() {
        state.pools.push(pool);
    } else {
        state.pools[id] = pool;
    }
    drop(state);
    Some((id as u32, cpu))
}

pub fn pool(bytes: u64, combined: bool, paged: bool, origin: Origin) -> Option<(u32, usize)> {
    pool_leaving(bytes, combined, paged, 0, origin)
}

fn pool_leaving(bytes: u64, combined: bool, paged: bool, spare: u64, origin: Origin) -> Option<(u32, usize)> {
    let um = get()?;
    let _waiting = pengvin_linux::title_wait::begin(|| [0; 4]);
    let paged = paged || !um.provider.shows_device_memory || um.door.ordered_moves();
    let unpooled = &UNPOOLED[origin_index(origin)][usize::from(combined)];
    if paged {
        unpooled.fetch_add(bytes, Ordering::Relaxed);
    }
    let on_card = if combined { um.card_room(um.vram, bytes, spare, origin) } else { paged && um.ram_side_full(bytes, spare, origin) };
    let home = paged
        && combined
        && matches!(origin, Origin::TitleCommitted | Origin::TitlePages)
        && bytes >= 1 << 20
        && bytes.is_multiple_of(K64 as u64)
        && um.card_room(um.door.arena().and_then(|arena| arena.home_type), bytes, spare, origin);
    let made = if on_card
        && let Some((name, cpu)) = um.made(bytes, true, paged)
    {
        Some((name, cpu, true))
    } else {
        let dense = !paged && !combined && origin == Origin::TitleCommitted;
        dense.then(|| um.dense_heap(bytes)).flatten()
            .or_else(|| um.made(bytes, home, paged))
            .map(|(name, cpu)| (name, cpu, false))
    };
    let Some((name, cpu, vram)) = made else {
        if paged {
            unpooled.fetch_sub(bytes, Ordering::Relaxed);
        }
        return None;
    };
    let mut state = um.state();
    if paged {
        unpooled.fetch_sub(bytes, Ordering::Relaxed);
    }
    let id = state.add(Pool {
        origin,
        name,
        vram,
        bytes,
        views: 0,
        dead: false,
        want_card: paged && combined,
        pages: if paged { pages_of(bytes, vram) } else { Vec::new() },
        places: Vec::new(),
    });
    drop(state);
    tracing::debug!(
        id,
        kb = bytes >> 10,
        vram,
        "unified memory: a pool of title memory in the card driver's own"
    );
    Some((id, cpu))
}

pub fn plain_pool(bytes: u64, origin: Origin) -> Option<(u32, usize)> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let um = get().filter(|um| tight_ram_side(um))?;
    let file = pengvin_linux::sys::memfd(c"title pages", libc::MFD_CLOEXEC, bytes as usize)
        .inspect_err(|why| tracing::warn!(mb = bytes >> 20, %why, "unified memory: no RAM apart from the card for title pages"))
        .ok()?;
    let store = pengvin_linux::mem::store(pengvin_linux::mem::Pages {
        kind: pengvin_linux::mem::Kind::Ram,
        fd: std::os::fd::IntoRawFd::into_raw_fd(file),
        ours: true,
        bytes: bytes as usize,
        grain: bytes.next_power_of_two() as usize,
        offsets: vec![Some(0)],
        whole: false,
        window: true,
        homed: false,
    })
    .ok()?;
    let Some(cpu) = pengvin_linux::mem::window(store) else {
        let _ = pengvin_linux::mem::close(store);
        return None;
    };
    let name = binds::Name::Plain(NEXT.fetch_add(1, Ordering::Relaxed));
    stores().insert(name, store);
    let pool = Pool { origin, name, vram: false, bytes, views: 0, dead: false, want_card: false, pages: Vec::new(), places: Vec::new() };
    Some((um.state().add(pool), cpu))
}

/// Where a pool of physical pages lives is chosen once, before the title first maps it: the card for write-combined memory, RAM for the rest. Nothing moves after.
pub fn pool_to_card(id: u32) -> Option<usize> {
    let um = get()?;
    let mut state = um.state();
    let pool = state.pools.get_mut(id as usize)?.as_mut()?;
    if pool.dead || pool.views != 0 || pool.plain() {
        return None;
    }
    if pool.vram {
        pool.want_card |= pool.paged();
        return None;
    }
    let (bytes, paged, origin) = (pool.bytes, pool.paged(), pool.origin);
    drop(state);
    // Shared memory has no card pools: a pool of pages gets a card home instead.
    let homed = shared() && paged;
    if homed && bytes >= TRANSIENT_LEAST && TRANSIENT_IN_RAM.on() {
        return None;
    }
    let kind = if homed { um.door.arena().and_then(|arena| arena.home_type) } else { um.vram };
    if !um.card_room(kind, bytes, 0, origin) {
        if paged {
            if let Some(Some(pool)) = um.state().pools.get_mut(id as usize)
                && !pool.dead
            {
                pool.want_card = true;
            }
            tracing::info!(
                id,
                mb = bytes >> 20,
                "unified memory: a pool of physical pages starts in RAM for want of card room, the title maps it write-combined; residency may move its pages"
            );
        }
        return None;
    }
    let unpooled = &UNPOOLED[origin_index(origin)];
    if paged {
        unpooled[1].fetch_add(bytes, Ordering::Relaxed);
    }
    let Some((name, cpu)) = um.made(bytes, true, paged) else {
        if paged {
            unpooled[1].fetch_sub(bytes, Ordering::Relaxed);
        }
        return None;
    };
    let mut state = um.state();
    let Some(pool) = state
        .pools
        .get_mut(id as usize)
        .and_then(Option::as_mut)
        .filter(|pool| !pool.vram && !pool.dead && pool.views == 0)
    else {
        drop(state);
        um.free(name);
        if paged {
            unpooled[1].fetch_sub(bytes, Ordering::Relaxed);
        }
        return None;
    };
    let old = Pool {
        origin,
        name: std::mem::replace(&mut pool.name, name),
        vram: false,
        bytes,
        views: 0,
        dead: true,
        want_card: false,
        pages: pool.pages.clone(),
        places: Vec::new(),
    };
    if !homed {
        pool.vram = true;
        pool.want_card = paged;
        let tick = TICK.load(Ordering::Relaxed);
        for page in &mut pool.pages {
            page.card = true;
            page.moving = false;
            page.asked = tick;
            page.how = Asked::BeforeMapped;
            page.forecast = false;
        }
    }
    // The new pages are the pool's now, and the old ones no pool's until `free` gives them back.
    let old_pages = paged.then(|| unpooled_pages(&old));
    if let Some((card, ram)) = old_pages {
        unpooled[1].fetch_sub(bytes, Ordering::Relaxed);
        unpooled[1].fetch_add(card, Ordering::Relaxed);
        unpooled[0].fetch_add(ram, Ordering::Relaxed);
    }
    drop(state);
    um.free(old.name);
    if let Some((card, ram)) = old_pages {
        unpooled[1].fetch_sub(card, Ordering::Relaxed);
        unpooled[0].fetch_sub(ram, Ordering::Relaxed);
    }
    if !homed || homes().is_some_and(|homes| homes.spots.contains_key(&name)) {
        tracing::info!(
            id,
            mb = bytes >> 20,
            "unified memory: a pool of physical pages starts on the card, the title maps it write-combined"
        );
    }
    Some(cpu)
}

/// It changes only while the pool has no view (`pool_to_card`).
pub fn store_of(id: u32) -> Option<pengvin_linux::mem::Store> {
    let um = get()?;
    let state = um.state();
    let pool = state.pools.get(id as usize)?.as_ref()?;
    let name = pool.name;
    drop(state);
    stores().get(&name).copied()
}

/// Whether pool `id`'s one memory is the card's.
pub fn lives_on_card(id: u32) -> bool {
    let name = initialized().and_then(|um| um.state().pools.get(id as usize)?.as_ref().map(|pool| pool.name));
    name.is_some_and(|name| HOMES.get().is_some_and(|homes| lock(homes).spots.contains_key(&name)))
}

/// How much of `bytes` the card has no room for as the one home of pools; 0 where pools have none there.
pub fn card_home_shortage(bytes: u64) -> u64 {
    let Some(um) = initialized().filter(|_| shared()) else {
        return 0;
    };
    let kind = um.door.arena().and_then(|arena| arena.home_type);
    kind.map_or(0, |kind| um.ctx.device_local_shortage(kind, bytes).max(waiting().saturating_sub(WAITING_SLACK)))
}

const WAITING_SLACK: u64 = 16 << 20;

pub fn home_fits(bytes: u64) -> bool {
    let Some(um) = initialized().filter(|_| shared() && GEOMETRY_FIRST.on()) else {
        return false;
    };
    um.door
        .arena()
        .and_then(|arena| arena.home_type)
        .is_some_and(|kind| um.ctx.device_local_fits(kind, bytes) || um.into_headroom(kind, bytes, Origin::TitlePages))
}

pub fn pool_gone(id: u32) {
    let Some(um) = initialized() else {
        return;
    };
    let mut state = um.state();
    let Some(Some(pool)) = state.pools.get_mut(id as usize) else {
        return;
    };
    pool.dead = true;
    // The card's entries left by a page-mapping copy's hide go with the pool, each giving back its count.
    let kept = take_card_kept_of(id);
    let hidden: usize = kept.iter().map(|&(at, len)| {
        WAITING.stage(shows_nothing(at, len), binds::Order::Next, None);
        len
    }).sum();
    kept_hidden(KeptHidden::PoolGone, hidden);
    let gone = state.pins(id, 0, kept.len() as u64);
    drop(state);
    if gone.is_none() && kept.is_empty() {
        return;
    }
    // Flush deferred GPU VA updates before destroying the backing BO so no pending unmap/remap leaves a stale GPU page table entry.
    // A pool the kept hides still wait for is freed when they bind.
    let failed = flush_pending_reveals();
    if let Some(pool) = gone {
        if failed == 0 {
            um.free(pool.name);
        } else {
            WAITING.keep(binds::Order::Next, Box::new(DeferredPoolFree(vec![pool])));
        }
    }
}

fn take_card_kept_of(id: u32) -> Vec<(usize, usize)> {
    let mut kept = card_kept_at();
    let mut out = Vec::new();
    kept.retain(|&at, &mut (len, pool)| {
        let of = pool == id;
        if of {
            out.push((at, len));
        }
        !of
    });
    out
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TitlePools {
    pub committed: u64,
    pub pages: u64,
    pub resources: u64,
}

impl TitlePools {
    pub fn total(&self) -> u64 {
        self.committed + self.pages + self.resources
    }
}

/// A pool let go of with views left counts until the last of them goes ([`pool_gone`]).
pub fn title_pool_bytes() -> TitlePools {
    let mut sum = TitlePools::default();
    let Some(um) = get() else {
        return sum;
    };
    for pool in um.state().pools.iter().flatten() {
        match pool.origin {
            Origin::TitleCommitted => sum.committed += pool.bytes,
            Origin::TitlePages => sum.pages += pool.bytes,
            Origin::TitleResources => sum.resources += pool.bytes,
            Origin::Images | Origin::Ours => {}
        }
    }
    sum
}

/// False also for a heap in the [`host_window`] the card can neither read from RAM nor hold
/// there: the title's memory is then placed again, below the window.
pub fn alias(id: u32, offset: u64, len: usize, at: usize) -> bool {
    if offset == 0
        && host_window().is_some_and(|window| window.heaps.start <= at && at + len <= window.heaps.end)
        && !heap_from_host(id, at as u64, len as u64)
    {
        return false;
    }
    map(id, offset, len, at, Access::ReadWrite, true, false)
}

/// A heap in the [`host_window`]: the card reads it from RAM, before the title first shows it,
/// or else holds it like the rest; false if neither works.
fn heap_from_host(id: u32, at: u64, len: u64) -> bool {
    let Some(um) = get() else {
        return true;
    };
    let pool = {
        let state = um.state();
        state.pools.get(id as usize).and_then(|pool| pool.as_ref()).and_then(|pool| match pool.name {
            binds::Name::Pool(pool) => Some(pool),
            binds::Name::Memory(_) | binds::Name::Plain(_) => None,
        })
    };
    match um.door.show_from_host(pool, at, len) {
        Ok(true) => tracing::info!(at = format_args!("{at:#x}"), mb = len >> 20, "a heap is read from RAM"),
        Ok(false) => tracing::warn!(at = format_args!("{at:#x}"), mb = len >> 20, "a heap stays on the card"),
        Err(result) => {
            tracing::warn!(result, at = format_args!("{at:#x}"), "a heap could not be shown from RAM or the card there");
            return false;
        }
    }
    true
}

#[derive(Clone, Copy)]
enum MapMode {
    Immediate,
    Deferred,
    Later,
    Private,
}

fn map(id: u32, offset: u64, len: usize, at: usize, access: Access, title: bool, defer: bool) -> bool {
    let mode = if defer { MapMode::Deferred } else { MapMode::Immediate };
    map_with(id, offset, len, at, access, title, mode)
}

fn map_with(
    id: u32,
    offset: u64,
    len: usize,
    at: usize,
    access: Access,
    title: bool,
    mode: MapMode,
) -> bool {
    assert!(
        access == Access::None || !crate::gpu_only::touches(at, len),
        "CPU-readable alias would overlap the GPU-only twin at {at:#x}+{len:#x}"
    );
    let Some(um) = get() else {
        return false;
    };
    let claim = claim_homes(at, len);
    let mut state = um.state();
    let Some(Some(pool)) = state.pools.get(id as usize) else {
        return false;
    };
    if offset.checked_add(len as u64).is_none_or(|end| end > pool.bytes) {
        return false;
    }
    let (name, plain) = (pool.name, pool.plain());
    let left_out = plain && views_over(&state.views, at, at + len).all(|(_, _, id, _)| state.plain(id));
    // Before the views under it are forgotten: one that stays has to be hidden later.
    if !lift_homes(at, len) {
        return false;
    }
    let (_, mut dead_pools) = forget(&mut state, at, len);
    // Before the show is staged, so a texture's hide of a kept range stages before it (`hide_card_kept`).
    dead_pools.extend(unkeep_card(&mut state, at, len).1);
    state.touched(at, len);
    // Under the state lock: see `cpu_only`.
    let asked_cpu_only = crate::cpu_only::REGISTRY.holds(at, len);
    if plain && !asked_cpu_only && !crate::cpu_only::unheld_covers(at, len) {
        crate::cpu_only::mapped_for_card(at, len);
    }
    let cpu_only = left_out || asked_cpu_only;
    let shown = {
        let _showing =
            pengvin_probe::span!("unified memory: the driver shows pages at title addresses");
        show(name, offset, len, at, access)
    };
    if !shown {
        drop(state);
        drop(claim);
        dead_pools.iter().for_each(free_pooled);
        return false;
    }
    // The card's part is staged under the state lock before the table's shown bit says the title shows it, so a reach that sees the bit sees the entry too.
    let step = crate::cpu_only::card_step(cpu_only, matches!(mode, MapMode::Deferred | MapMode::Later), true);
    let entry = if plain { shows_nothing(at, len) } else { shows(name, offset, at, len, binds::Shadow::Follows) };
    let now = if step == CardStep::Queue && matches!(mode, MapMode::Later) && dead_pools.is_empty() {
        WAITING.stage_later(entry, MOST_LATER);
        None
    } else {
        stage_card(step, entry, &mut dead_pools, matches!(mode, MapMode::Private))
    };
    record_view(&mut state, at, len, id, offset, true);
    if let Some(Some(pool)) = state.pools.get_mut(id as usize) {
        pool.views += 1;
    }
    drop(state);
    drop(claim);
    // `show` has the CPU mapping in the kernel once it returns, deferred or not, so a write watch over it reads it as written until its next reset.
    pengvin_linux::mem::dirty::remapped(at, len);
    if !finish_card(step, now, dead_pools, cpu_only, true, len, bind_stats::Site::Map) {
        // The CPU view is taken back with the card's, so the pool can go.
        unmap(at, len, false, title);
        return false;
    }
    if title {
        notify_mapped(at as u64, len as u64);
    }
    true
}

fn record_view(state: &mut State, at: usize, len: usize, id: u32, offset: u64, title_view: bool) {
    if let Err(err) = crate::title_memory::in_window(at, len) {
        tracing::error!(%err, what = "view map", "title_memory: a view outside the 128 GiB window");
    }
    state.views.insert(at, (len, id, offset));
    let _ = pengvin_linux::mem::publish(at, len);
    crate::console_side::pages_shown(at as u64, len as u64, id, offset);
    if let Some(Some(pool)) = state.pools.get_mut(id as usize) {
        pool.name_places(at, offset, len as u64);
    }
    let tick = TICK.load(Ordering::Relaxed);
    if let Some(Some(pool)) = state.pools.get_mut(id as usize)
        && pool.paged()
        && len != 0
    {
        let title_view = title_view && pool.origin == Origin::TitlePages;
        let (first, last) = ((offset / GRAIN) as usize, ((offset + len as u64 - 1) / GRAIN) as usize);
        for page in pool.pages.iter_mut().take(last + 1).skip(first) {
            page.last = tick;
            page.had_title_view |= title_view;
        }
    }
}

fn stage_card(
    step: CardStep,
    entry: binds::Bind,
    dead_pools: &mut Vec<Pool>,
    private: bool,
) -> Option<binds::Order> {
    match step {
        CardStep::Reveal => Some(if private {
            stage_private([entry])
        } else {
            stage_now([entry])
        }),
        CardStep::Queue => {
            let kept = (!dead_pools.is_empty()).then(|| {
                Box::new(DeferredPoolFree(std::mem::take(dead_pools))) as Box<dyn std::any::Any + Send>
            });
            WAITING.stage(entry, binds::Order::Next, kept);
            None
        }
        CardStep::Free | CardStep::Keep => None,
    }
}

fn finish_card(step: CardStep, now: Option<binds::Order>, dead_pools: Vec<Pool>, cpu_only: bool, shown: bool, len: usize, site: bind_stats::Site) -> bool {
    match step {
        CardStep::Reveal => return now.is_some_and(|order| bind_staged(order, dead_pools, site)),
        CardStep::Free => dead_pools.iter().for_each(free_pooled),
        CardStep::Queue => {}
        CardStep::Keep => {
            if cpu_only {
                crate::cpu_only::left_out(shown, len);
            }
            if !dead_pools.is_empty() {
                keep_until_shown(DeferredPoolFree(dead_pools));
            }
        }
    }
    true
}

pub fn records_in_ram() -> bool {
    RECORDS_IN_RAM.on()
}

pub fn notify_mapped(at: u64, len: u64) {
    far::told(at as usize, len as usize);
    crate::console_side::notify_mapped(at, len);
}

/// A DirectStorage write at the pager's card address.
pub fn pager_landed(at: u64, len: u64) {
    notify_mapped(at, len);
    writeback(at, len);
}

/// Invalidate earlier scans without forcing unchanged bytes over the card's copy.
pub fn rescan_cpu_writes(at: u64, len: u64) {
    arena::written(at as usize, len as usize);
    if let Some(arena) = initialized().and_then(|um| um.door.arena()) {
        arena.invalidate_feed();
    }
}

/// Send the written range even if it matches the feed's CPU shadow.
pub fn writeback(at: u64, len: u64) {
    arena::written(at as usize, len as usize);
    if let Some(um) = initialized() {
        um.door.announce(at, at + len);
    }
}

/// Tells our images the title's CPU rewrote `[at, at + len)`, through every address that shows the same pool bytes:
/// the title may write through one view and have the card read through another.
pub fn rewritten_all_views(at: u64, len: u64) {
    if len == 0 {
        return;
    }
    if let Some(um) = get() {
        let mut state = um.state();
        let tick = tick();
        let State { pools, views, .. } = &mut *state;
        pages_under(views, at as usize, len as usize, |id, index, _, _| {
            if let Some(Some(pool)) = pools.get_mut(id as usize)
                && pool.paged()
                && !pool.dead
                && let Some(page) = pool.pages.get_mut(index as usize)
                && !page.gone
            {
                page.forecast = false;
                page.activity.note(tick, true);
            }
        });
    }
    let aliases = pengvin_linux::mem::transact(|table| table.aliases(at as usize..at.saturating_add(len) as usize));
    notify_mapped(at, len);
    for range in aliases {
        notify_mapped(range.start as u64, range.len() as u64);
    }
}

struct DeferredPoolFree(Vec<Pool>);

impl Drop for DeferredPoolFree {
    fn drop(&mut self) {
        self.0.iter().for_each(free_pooled);
    }
}

fn free_pooled(pool: &Pool) {
    if let Some(um) = get() {
        um.free(pool.name);
    }
}

fn forget(state: &mut State, at: usize, len: usize) -> (Vec<(usize, usize, u32)>, Vec<Pool>) {
    if !state.kept.is_empty() {
        break_kept(&mut state.kept, at, len);
    }
    let mut removed = Vec::new();
    let mut dead_pools = Vec::new();
    for piece in cut(&mut state.views, at, at + len) {
        let (_, id, offset) = piece.was;
        if let Some(Some(pool)) = state.pools.get_mut(id as usize) {
            pool.leave_places(offset + (piece.from - piece.start) as u64, (piece.to - piece.from) as u64);
        }
        removed.push((piece.from, piece.to - piece.from, id));
        dead_pools.extend(state.pins(id, piece.left, 1));
    }
    (removed, dead_pools)
}

pub fn unalias(at: usize, len: usize) {
    if len != 0 {
        crate::console_side::release_range(at as u64, len as u64, crate::console_side::Freed::Alias);
    }
    unmap(at, len, false, true);
}

fn unmap(at: usize, len: usize, defer: bool, title: bool) -> bool {
    let Some(um) = get() else {
        return false;
    };
    let claim = claim_homes(at, len);
    let mut state = um.state();
    state.touched(at, len);
    if !lift_homes(at, len) {
        return false;
    }
    let mut done = hide(at, len);
    let keeps = CARD_KEEPS.with(std::cell::Cell::get);
    let (pieces, mut dead_pools) = forget(&mut state, at, len);
    // Under the state lock: see `cpu_only`.
    let left_out = !pieces.is_empty() && pieces.iter().all(|&(_, _, id)| state.plain(id));
    let cpu_only = left_out || crate::cpu_only::REGISTRY.holds(at, len);
    let step = crate::cpu_only::card_step(cpu_only, defer, done && !pieces.is_empty());
    // The card's page-table writes, not their count, are what a page-mapping copy costs at its queue point
    // (#1010 P118), and a burst after an aim press hides about as many pages as it shows (#1985). The title
    // reads no page it hid (the console faults there). Each part left on the card pins its pool, so the card
    // reads memory that is still ours until the address is shown again or the pool goes (`card_kept`).
    // Texture pages are hidden as before: a retile of a hidden page reads zero.
    let step = if keeps
        && dead_pools.is_empty()
        && matches!(step, CardStep::Queue | CardStep::Reveal)
        && pieces.iter().all(|&(_, _, id)| matches!(state.pools.get(id as usize), Some(Some(pool)) if !pool.dead))
    {
        card_kept(&mut state, &pieces);
        CardStep::Free
    } else {
        step
    };
    let now = stage_card(step, shows_nothing(at, len), &mut dead_pools, false);
    drop(state);
    drop(claim);
    done &= finish_card(step, now, dead_pools, cpu_only, false, len, bind_stats::Site::Unmap);
    if title {
        crate::console_side::notify_unmapped(at as u64, len as u64);
    }
    done
}

pub(crate) fn image_pool(bytes: u64) -> Option<(u32, usize)> {
    pool_leaving(bytes, true, true, card_reserve(), Origin::Images)
}

pub(crate) fn reserve(bytes: usize) -> Option<usize> {
    get()?;
    let at = allocate(None, false, bytes.next_multiple_of(CELL), mem::MEM_RESERVE, mem::PAGE_NOACCESS);
    (at != 0).then_some(at)
}

pub(crate) fn unreserve(at: usize) {
    unsafe { mem::VirtualFree(at as *mut c_void, 0, mem::MEM_RELEASE) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImagePageMap {
    pub id: u32,
    pub offset: u64,
    pub len: usize,
    pub at: usize,
    pub cpu: bool,
}

fn show_image_pages_batch_with(
    state_lock: &Mutex<State>,
    waiting: &binds::Pending,
    entries: &[ImagePageMap],
    mut show: impl FnMut(binds::Name, u64, usize, usize, Access) -> bool,
    mut hide: impl FnMut(usize, usize) -> bool,
    bind: impl FnOnce(binds::Order) -> bool,
    free_pool: impl FnMut(&Pool),
) -> Result<(), Vec<usize>> {
    if entries.is_empty() {
        return Ok(());
    }
    let names = {
        let mut state = lock(state_lock);
        let names: Option<Vec<binds::Name>> = entries
            .iter()
            .map(|e| match state.pools.get(e.id as usize) {
                Some(Some(pool)) if e.offset.checked_add(e.len as u64).is_some_and(|end| end <= pool.bytes) => Some(pool.name),
                _ => None,
            })
            .collect();
        let Some(names) = names else {
            return Err(Vec::new());
        };
        // Pin all target pools under one lock so concurrent `free_pool` cannot destroy them while `show` and the one `bind` run.
        for e in entries {
            state.pins(e.id, 1, 0);
        }
        names
    };

    let failed_at = {
        let _showing = pengvin_probe::span!("unified memory: the driver shows image pages");
        entries
            .iter()
            .zip(&names)
            .position(|(e, &name)| !show(name, e.offset, e.len, e.at, if e.cpu { Access::ReadWrite } else { Access::None }))
    };

    if let Some(k) = failed_at {
        let stuck: Vec<bool> = entries[..k].iter().map(|e| !hide(e.at, e.len)).collect();
        let mut keep: Vec<usize> = (0..k).filter(|&i| stuck[i]).collect();
        keep.push(k);
        let dead_pools: Vec<Pool> = {
            let mut state = lock(state_lock);
            // Keep `pool.views` pinned for any entry whose rollback `hide` failed: `free_pool` must not destroy a BO RADV's alias table still references.
            entries
                .iter()
                .enumerate()
                .filter(|&(i, _)| !stuck.get(i).is_some_and(|&stuck| stuck))
                .filter_map(|(_, e)| state.pins(e.id, 0, 1))
                .collect()
        };
        dead_pools.iter().for_each(free_pool);
        return Err(keep);
    }

    let mut dead_pools = Vec::new();
    let order = {
        let mut state = lock(state_lock);
        for e in entries {
            dead_pools.extend(unkeep_card(&mut state, e.at, e.len).1);
        }
        // Staged under the state lock before the shown bit is set; images are read through their image, so their pages' shadow reads zero.
        let runs = entries.iter().zip(&names);
        let order = stage_now_in(waiting, runs.map(|(e, &name)| shows(name, e.offset, e.at, e.len, binds::Shadow::Zero)));
        for e in entries {
            dead_pools.extend(forget(&mut state, e.at, e.len).1);
            state.touched(e.at, e.len);
            record_view(&mut state, e.at, e.len, e.id, e.offset, false);
        }
        order
    };
    let bound = {
        let _showing = pengvin_probe::span!("unified memory: the driver shows image pages");
        bind(order)
    };
    after_bind(waiting, bound, dead_pools, free_pool);
    Ok(())
}

fn after_bind(waiting: &binds::Pending, bound: bool, dead_pools: Vec<Pool>, free_pool: impl FnMut(&Pool)) {
    if bound {
        dead_pools.iter().for_each(free_pool);
    } else if !dead_pools.is_empty() {
        waiting.keep(binds::Order::Next, Box::new(DeferredPoolFree(dead_pools)));
    }
}

pub(crate) fn show_image_pages_batch(entries: &[ImagePageMap]) -> Result<(), Vec<usize>> {
    if entries.is_empty() {
        return Ok(());
    }
    let Some(um) = get() else {
        return Err(Vec::new());
    };
    show_image_pages_batch_with(
        &um.state,
        &WAITING,
        entries,
        show,
        hide,
        |order| bind_staged(order, Vec::new(), bind_stats::Site::ImageShow),
        free_pooled,
    )
}

pub(crate) fn show_image_pages(id: u32, offset: u64, len: usize, at: usize, cpu: bool) -> bool {
    show_image_pages_batch(&[ImagePageMap { id, offset, len, at, cpu }]).is_ok()
}

fn has_view(state: &State, at: usize, len: usize) -> bool {
    at.checked_add(len).is_some_and(|end| overlapping(&state.views, at, end).next().is_some())
}

fn hide_image_pages_with(
    state_lock: &Mutex<State>,
    waiting: &binds::Pending,
    at: usize,
    len: usize,
    hide: impl FnOnce(usize, usize) -> bool,
    bind: impl FnOnce(binds::Order) -> bool,
    free_pool: impl FnMut(&Pool),
) -> bool {
    let mut state = lock(state_lock);
    if !has_view(&state, at, len) {
        state.touched(at, len);
        return true;
    }
    drop(state);

    if !hide(at, len) {
        return false;
    }

    let mut state = lock(state_lock);
    state.touched(at, len);
    let (_, dead_pools) = forget(&mut state, at, len);
    let order = stage_now_in(waiting, [shows_nothing(at, len)]);
    drop(state);

    after_bind(waiting, bind(order), dead_pools, free_pool);
    true
}

pub(crate) fn hide_image_pages(at: usize, len: usize) -> bool {
    let Some(um) = get() else {
        return false;
    };
    hide_image_pages_with(
        &um.state,
        &WAITING,
        at,
        len,
        hide,
        |order| bind_staged(order, Vec::new(), bind_stats::Site::ImageHide),
        free_pooled,
    )
}

/// Redirects the card's view of `[at, at + len)` to `memory` from `offset` in place (`AMDGPU_VA_OP_REPLACE`); the title's CPU mapping is unchanged.
/// `at`, `offset` and `len` are whole 64 KiB pages and every byte of the range must be shown to the title; a range already redirected in part is refused.
pub fn map_gpu_only_keep_cpu(memory: u64, offset: u64, len: usize, at: usize) -> bool {
    let Some(um) = get() else {
        return false;
    };
    map_gpu_only_keep_cpu_with(
        &um.state,
        memory,
        offset,
        len,
        at,
        || {
            let order = stage_private([shows(binds::Name::Memory(memory), offset, at, len, binds::Shadow::Follows)]);
            if flush_waiting(None, |o| o == order, bind_stats::Why::List(bind_stats::Site::KeepCpu)) == 0 {
                return true;
            }
            let state = um.state();
            WAITING.requeue(order, binds::Order::Next);
            for entry in title_entries(&state, at, len) {
                WAITING.stage(entry, binds::Order::Next, None);
            }
            false
        },
        free_pooled,
    )
}

pub fn joins_binds() -> bool {
    JOINED_BINDS.on()
}

pub fn shows_whole_blocks() -> bool {
    WHOLE_BLOCKS.on()
}

pub fn on_nvk() -> bool {
    arena::on_nvk()
}

pub fn map_gpu_only_at_queue_point(memory: u64, offset: u64, len: usize, at: usize) -> bool {
    let Some(um) = get() else {
        return false;
    };
    let stage = || {
        WAITING.stage(shows(binds::Name::Memory(memory), offset, at, len, binds::Shadow::Follows), binds::Order::Next, None);
        true
    };
    map_gpu_only_keep_cpu_with(&um.state, memory, offset, len, at, stage, free_pooled)
}

pub fn restore_gpu_identities(ranges: &[(usize, usize)]) -> Vec<bool> {
    let Some(um) = get() else {
        return vec![false; ranges.len()];
    };
    let order = {
        let state = um.state();
        let redirected = |&(at, len): &(usize, usize)| state.kept.get(&at).is_some_and(|kept| kept.len == len && kept.shown);
        (!ranges.is_empty() && ranges.iter().all(redirected))
            .then(|| stage_private(ranges.iter().flat_map(|&(at, len)| title_entries(&state, at, len))))
    };
    if !order.is_some_and(|order| bind_staged(order, Vec::new(), bind_stats::Site::KeepCpu)) {
        return ranges.iter().map(|&(at, len)| restore_gpu_identity(at, len)).collect();
    }
    let mut dead = Vec::new();
    {
        let mut state = um.state();
        for &(at, len) in ranges {
            dead.extend(unkeep_cpu(&mut state, at));
            state.touched(at, len);
        }
    }
    ranges.iter().for_each(|&(at, len)| swaps::note(at, len, false));
    dead.iter().for_each(free_pooled);
    vec![true; ranges.len()]
}

/// Undoes [`map_gpu_only_keep_cpu`] for the range redirected at `at` (`len` as given). False when no redirect starts there or the driver refused.
pub fn restore_gpu_identity(at: usize, len: usize) -> bool {
    let Some(um) = get() else {
        return false;
    };
    let give_back = || {
        let entries = title_entries(&um.state(), at, len);
        bind_staged(stage_private(entries), Vec::new(), bind_stats::Site::KeepCpu)
    };
    restore_gpu_identity_with(&um.state, at, len, give_back, free_pooled)
}

pub fn gpu_only_keep_cpu_intact(at: usize) -> Option<bool> {
    let um = get()?;
    um.state().kept.get(&at).map(|kept| !kept.broken)
}

pub struct PagerHeap {
    pub capacity: u64,
    pub rdna: crate::vk::host::Rdna,
    pub budget: crate::residency::HeapBudget,
}

pub const GTT_BIND_FLOOR: u64 = 512 << 20;

pub enum PagerRequest {
    Prefetch,
    Bind,
    Restore,
    Share,
}

impl PagerHeap {
    pub fn room(&self, sample: crate::d3d12x::accounts::BudgetSample, request: PagerRequest) -> u64 {
        if matches!(request, PagerRequest::Prefetch) {
            return self.budget.optional(sample);
        }
        let gtt_free = sample.gtt_total.saturating_sub(sample.gtt_used);
        if sample.gtt_total != 0 && gtt_free < GTT_BIND_FLOOR {
            return 0;
        }
        let restores = matches!(request, PagerRequest::Restore)
            && self.rdna == crate::vk::host::Rdna::Rdna4
            && (15 << 30..=16 << 30).contains(&self.capacity);
        let reserve = if restores || matches!(request, PagerRequest::Share) {
            self.budget.least()
        } else {
            self.budget.reserve
        };
        self.budget.beyond(sample, reserve)
    }
}

pub fn shared_streaming_pool(bytes: u64) -> Option<u32> {
    let um = get()?;
    if um.ctx.driver_id != crate::vk::ffi::VK_DRIVER_ID_MESA_NVK
        || !um.provider.shows_device_memory
        || bytes != GRAIN
        || STREAMED_COPIES.on()
    {
        return None;
    }
    let spare = card_reserve().saturating_add(1 << 30);
    pool_leaving(bytes, true, true, spare, Origin::TitlePages).map(|(id, _)| id)
}

pub fn pager_heap() -> Option<PagerHeap> {
    let um = get()?;
    if !um.provider.shows_device_memory || um.ctx.driver_id == crate::vk::ffi::VK_DRIVER_ID_MESA_NVK && !STREAMED_COPIES.on() {
        return None;
    }
    let heap = um.ctx.memory_properties.memoryTypes[um.vram_mapped? as usize].heapIndex;
    Some(PagerHeap {
        capacity: um.ctx.memory_properties.memoryHeaps[heap as usize].size,
        rdna: um.ctx.host().menu.rdna,
        budget: um.ctx.measured_heap(heap)?,
    })
}

pub fn pager_memory(bytes: usize, request: PagerRequest) -> Option<(u64, usize)> {
    let um = get()?;
    let heap = pager_heap()?;
    if heap.room(crate::d3d12x::accounts::cached_budget_sample(), request) < bytes as u64 {
        return None;
    }
    um.mapped_memory(bytes as u64, um.vram_mapped?, crate::footprint::Site::PagerSlab)
}

pub struct KeepCpuMemory {
    pub memory: u64,
    pub cpu: usize,
    kind: u32,
}

impl KeepCpuMemory {
    pub fn buffer(&self, bytes: u64, usage: u32) -> Option<u64> {
        buffer_over(self.memory, self.kind, bytes, usage)
    }
}

pub fn memory_for_keep_cpu(bytes: usize, site: crate::footprint::Site) -> Option<KeepCpuMemory> {
    let um = get().filter(|um| um.provider.shows_device_memory)?;
    let bytes = bytes as u64;
    let made = |kind: u32| {
        let (memory, cpu) = um.memory_of(bytes, kind, site)?;
        Some(KeepCpuMemory { memory, cpu, kind })
    };
    let window = || {
        let kind = um.ctx.find_memory_type(u32::MAX, DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT, 0)?;
        um.ctx.device_local_fits(kind, bytes).then_some(kind)
    };
    um.vram_mapped
        .filter(|_| um.card_room(um.vram_mapped, bytes, 0, Origin::Ours))
        .or_else(window)
        .and_then(made)
        .or_else(|| made(um.ram?))
}

/// A `VkBuffer` over the first `bytes` of `memory`, exported as opaque fd and bound at offset 0; destroy it before the memory is freed.
pub fn keep_cpu_buffer(memory: u64, bytes: u64, usage: u32) -> Option<u64> {
    buffer_over(memory, get()?.vram_mapped?, bytes, usage)
}

fn buffer_over(memory: u64, kind: u32, bytes: u64, usage: u32) -> Option<u64> {
    use crate::vk::ffi::*;
    let ctx = crate::vk::VkContext::global().ok()?;
    let external = VkExternalMemoryBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        pNext: std::ptr::null(),
        handleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    // Pager copies and descriptor uploads can run on either graphics or compute.
    let info = crate::vk::context::buffer_create_info(bytes, usage, &ctx.shared_families, (&raw const external).cast());
    let mut buffer = VK_NULL_HANDLE;
    if unsafe { (ctx.dev.create_buffer)(ctx.device, &info, std::ptr::null(), &mut buffer) } != VK_SUCCESS {
        return None;
    }
    let mut reqs = VkMemoryRequirements::default();
    unsafe { (ctx.dev.get_buffer_memory_requirements)(ctx.device, buffer, &mut reqs) };
    let fits = reqs.memoryTypeBits & (1 << kind) != 0 && reqs.size <= bytes;
    if !fits || unsafe { (ctx.dev.bind_buffer_memory)(ctx.device, buffer, memory, 0) } != VK_SUCCESS {
        tracing::warn!(fits, bits = reqs.memoryTypeBits, kind, size = reqs.size, "unified memory: no buffer over the kept card memory");
        unsafe { (ctx.dev.destroy_buffer)(ctx.device, buffer, std::ptr::null()) };
        return None;
    }
    Some(buffer)
}

/// Destroys a buffer [`keep_cpu_buffer`] made, before its memory is freed.
pub fn destroy_keep_cpu_buffer(buffer: u64) {
    let Ok(ctx) = crate::vk::VkContext::global() else {
        return;
    };
    // SAFETY: a buffer of ours, which nothing records into any more (its slab is given back).
    unsafe { (ctx.dev.destroy_buffer)(ctx.device, buffer, std::ptr::null()) };
}

pub fn free_card_memory_for_keep_cpu(memory: u64) {
    if let Some(um) = get() {
        um.free(binds::Name::Memory(memory));
    }
}

fn keep_cpu_plan(state: &State, memory: u64, offset: u64, len: usize, at: usize) -> Result<Vec<u32>, KeepCpuRefusal> {
    if len == 0 || (at | len) & (K64 - 1) != 0 || offset & (K64 as u64 - 1) != 0 {
        return Err(KeepCpuRefusal::Misaligned);
    }
    if !inside(at, len) {
        return Err(KeepCpuRefusal::Outside);
    }
    if memory == 0 || offset.checked_add(len as u64).is_none() {
        return Err(KeepCpuRefusal::NoMemory);
    }
    let end = at + len;
    if state.kept.range(..end).next_back().is_some_and(|(&base, kept)| base + kept.len > at) {
        return Err(KeepCpuRefusal::Overlap);
    }
    let mut cur = at;
    let mut pools = Vec::new();
    for (lo, hi, id, _) in views_over(&state.views, at, end) {
        if lo > cur {
            return Err(KeepCpuRefusal::NotShown);
        }
        cur = hi;
        if !pools.contains(&id) {
            pools.push(id);
        }
    }
    if cur < end || pools.iter().any(|&id| !matches!(state.pools.get(id as usize), Some(Some(_)))) {
        return Err(KeepCpuRefusal::NotShown);
    }
    Ok(pools)
}

fn break_kept(kept: &mut BTreeMap<usize, KeptCpu>, at: usize, len: usize) {
    let end = at.saturating_add(len);
    for (&base, redirect) in kept.range_mut(..end) {
        if base + redirect.len <= at || redirect.broken {
            continue;
        }
        redirect.broken = true;
        tracing::warn!(
            at = format_args!("{base:#x}"),
            len = redirect.len,
            memory = format_args!("{:#x}", redirect.memory),
            offset = redirect.offset,
            by = format_args!("{at:#x}+{len:#x}"),
            shown = redirect.shown,
            "unified memory: a title map or unmap came over a range the card sees in memory of ours; the driver ended that redirect there"
        );
    }
}

fn map_gpu_only_keep_cpu_with(
    state_lock: &Mutex<State>,
    memory: u64,
    offset: u64,
    len: usize,
    at: usize,
    show: impl FnOnce() -> bool,
    free_pool: impl FnMut(&Pool),
) -> bool {
    let mut state = lock(state_lock);
    let pools = match keep_cpu_plan(&state, memory, offset, len, at) {
        Ok(pools) => pools,
        Err(why) => {
            drop(state);
            tracing::warn!(?why, at = format_args!("{at:#x}"), len, offset, "unified memory: no card-only redirect with the CPU's pages kept");
            return false;
        }
    };
    // Pinned and recorded before the lock is let go, so a title unmap cannot free the pools and a second redirect is refused.
    for &id in &pools {
        state.pins(id, 1, 0);
    }
    state.kept.insert(at, KeptCpu { len, memory, offset, pools, shown: false, broken: false });
    state.touched(at, len);
    drop(state);

    let shown = show();

    let mut state = lock(state_lock);
    if !shown {
        let dead = unkeep_cpu(&mut state, at);
        state.touched(at, len);
        drop(state);
        dead.iter().for_each(free_pool);
        tracing::warn!(at = format_args!("{at:#x}"), len, offset, "unified memory: the driver refused a card-only redirect with the CPU's pages kept");
        return false;
    }
    if let Some(kept) = state.kept.get_mut(&at) {
        kept.shown = true;
    }
    state.touched(at, len);
    drop(state);
    swaps::note(at, len, true);
    true
}

fn unkeep_cpu(state: &mut State, at: usize) -> Vec<Pool> {
    let pools = state.kept.remove(&at).map(|kept| kept.pools).unwrap_or_default();
    pools.into_iter().filter_map(|id| state.pins(id, 0, 1)).collect()
}

fn restore_gpu_identity_with(
    state_lock: &Mutex<State>,
    at: usize,
    len: usize,
    give_back: impl FnOnce() -> bool,
    free_pool: impl FnMut(&Pool),
) -> bool {
    if !lock(state_lock).kept.get(&at).is_some_and(|kept| kept.len == len && kept.shown) {
        return false;
    }

    if !give_back() {
        tracing::warn!(at = format_args!("{at:#x}"), len, "unified memory: the driver did not give the card the title's pages back");
        return false;
    }

    let mut state = lock(state_lock);
    let dead = unkeep_cpu(&mut state, at);
    state.touched(at, len);
    drop(state);
    swaps::note(at, len, false);
    dead.iter().for_each(free_pool);
    true
}

pub(crate) fn gives_image_pages() -> bool {
    get().is_some_and(|um| um.gives)
}

struct PoolRange {
    grains: std::ops::Range<usize>,
    backing: std::ops::Range<usize>,
}

impl Um {
    fn whole_grains(&self, pool: &Pool, offset: u64, len: u64) -> Option<PoolRange> {
        let end = offset.checked_add(len)?;
        let whole = len != 0 && offset.is_multiple_of(GRAIN) && end <= pool.bytes && (end % GRAIN == 0 || end == pool.bytes);
        let pages = |grain| (offset / grain) as usize..end.div_ceil(grain) as usize;
        (whole && pool.paged() && !pool.dead).then(|| PoolRange {
            grains: pages(GRAIN),
            backing: pages(self.backing_grain(pool.vram)),
        })
    }
}

/// Gives the whole 2 MiB pages `[offset, offset + len)` of a pool back to the system: what they held is gone.
/// The driver refuses the range whole when any address still shows part of it.
pub(crate) fn give_image_pages(id: u32, offset: u64, len: u64) -> bool {
    let Some(um) = get() else {
        return false;
    };
    // The state's lock is not held over the driver's call (closing buffers takes milliseconds); the caller owns the range meanwhile and the driver refuses a give while an address shows part of it.
    let (name, range, want_card) = {
        let state = um.state();
        let Some(Some(pool)) = state.pools.get(id as usize) else {
            return false;
        };
        let Some(range) = um.whole_grains(pool, offset, len) else {
            return false;
        };
        (pool.name, range, pool.want_card)
    };
    if !um.pages_gone(name, range.backing.clone()) {
        return false;
    }
    let pool = name.id();
    if !um.change(PageAction::Release { pool }, offset, len) {
        // Refused before anything closed, or stopped part way: the second leaves pages without a buffer that we count as held, so they are made again.
        if !um.change(PageAction::Restore { pool, card: want_card }, offset, len) {
            tracing::warn!(id, offset, len, "unified memory: pages of a pool neither given back nor made again");
        }
        um.pages_back(name, range.backing);
        return false;
    }
    if let Some(Some(pool)) = um.state().pools.get_mut(id as usize) {
        for page in &mut pool.pages[range.grains] {
            page.card = false;
            page.forecast = false;
            page.gone = true;
        }
    }
    true
}

thread_local! {
    /// Where this thread's last [`take_image_pages`] spent its time, in µs.
    static TAKE_PARTS: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
}

pub(crate) fn last_take_parts() -> [u64; 3] {
    TAKE_PARTS.get()
}

struct TakeParts {
    began: std::time::Instant,
    lock: u64,
    room: u64,
    locked: u64,
}

impl Drop for TakeParts {
    fn drop(&mut self) {
        TAKE_PARTS.set([self.lock, self.room, (self.began.elapsed().as_micros() as u64).saturating_sub(self.locked)]);
    }
}

pub(crate) fn take_image_pages(id: u32, offset: u64, len: u64) -> bool {
    if pengvin_probe::ON {
        TAKE_PARTS.set([0; 3]);
    }
    let Some(um) = get() else {
        return false;
    };
    let began = pengvin_probe::ON.then(std::time::Instant::now);
    let since = || began.map_or(std::time::Duration::ZERO, |began| began.elapsed());
    let (want_card, origin) = {
        let state = um.state();
        let Some(Some(pool)) = state.pools.get(id as usize) else {
            return false;
        };
        (pool.want_card, pool.origin)
    };
    let first_lock = since();
    let card = want_card && um.card_room(um.vram, len, card_reserve(), origin);
    let room = since();
    let mut state = um.state();
    let Some(Some(pool)) = state.pools.get_mut(id as usize) else {
        return false;
    };
    let Some(range) = um.whole_grains(pool, offset, len) else {
        return false;
    };
    let locked = since();
    let us = |d: std::time::Duration| d.as_micros() as u64;
    let _parts = began.map(|began| TakeParts { began, lock: us(first_lock) + us(locked.saturating_sub(room)), room: us(room.saturating_sub(first_lock)), locked: us(locked) });
    if pool.pages[range.grains.clone()].iter().all(|p| !p.gone) {
        return true;
    }
    if !um.change(PageAction::Restore { pool: pool.name.id(), card }, offset, len) {
        return false;
    }
    um.pages_back(pool.name, range.backing);
    let tick = TICK.load(Ordering::Relaxed);
    for page in &mut pool.pages[range.grains] {
        if !page.gone {
            continue;
        }
        page.gone = false;
        page.moving = false;
        page.activity = Activity::default();
        page.noted = false;
        page.forecast = false;
        page.asked = 0;
        page.how = Asked::Never;
        page.card = card;
        page.last = tick;
    }
    true
}

const ADDRESSED_SIZE: u64 = (4 << 30) - (64 << 10);
const ADDRESSED_STRIDE: u64 = 2 << 30;

const ADDRESSED_USAGE: u32 = {
    use crate::vk::ffi::*;
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT
        | VK_BUFFER_USAGE_TRANSFER_DST_BIT
        | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
        | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT
        | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
        | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
        | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
        | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
        | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
};

pub fn addressed_buffer(ctx: &crate::vk::VkContext, size: u64) -> Option<u64> {
    use crate::vk::ffi::*;
    let mut usage = ADDRESSED_USAGE;
    if ctx.extensions.acceleration_structure {
        usage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    }
    // Title draws and compute read the same addresses that a prologue or a copy writes.
    let info = crate::vk::context::buffer_create_info(size, usage, &ctx.shared_families, std::ptr::null());
    let mut buffer = VK_NULL_HANDLE;
    let made = unsafe { (ctx.dev.create_buffer)(ctx.device, &info, std::ptr::null(), &mut buffer) };
    (made == VK_SUCCESS).then_some(buffer)
}

fn identity_memory(
    ctx: &crate::vk::VkContext,
    provider: &crate::vk::provider::Provider,
    ram: Option<u32>,
) -> Option<(Vec<(u64, u64)>, u32)> {
    use crate::vk::ffi::*;
    let probe = addressed_buffer(ctx, K64 as u64)?;
    let mut reqs = VkMemoryRequirements::default();
    unsafe { (ctx.dev.get_buffer_memory_requirements)(ctx.device, probe, &mut reqs) };
    unsafe { (ctx.dev.destroy_buffer)(ctx.device, probe, std::ptr::null()) };
    let window = provider.window();
    let kind = if window.is_some() { ram } else { crate::vk::host::identity_type(&ctx.memory_properties) }
        .filter(|&kind| reqs.memoryTypeBits & (1 << kind) != 0)?;
    let mut windows = Vec::new();
    let mut base = SPACE.0 as u64;
    while base < SPACE.1 as u64 {
        let size = window_size(base);
        let at = VkMemoryOpaqueCaptureAddressAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            opaqueCaptureAddress: base,
        };
        let addressed = VkMemoryAllocateFlagsInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            pNext: (&raw const at).cast(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT | VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
            deviceMask: 0,
        };
        let info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&raw const addressed).cast(),
            allocationSize: size,
            memoryTypeIndex: kind,
        };
        let mut memory = 0u64;
        crate::footprint::site(crate::footprint::Site::UmPool);
        let allocated = match window {
            Some(create) => unsafe { create(ctx.device, base, size, kind, &mut memory) },
            None => unsafe { (ctx.dev.allocate_memory)(ctx.device, &info, std::ptr::null(), &mut memory) },
        };
        if allocated != VK_SUCCESS {
            for &(_, memory) in &windows {
                unsafe { (ctx.dev.free_memory)(ctx.device, memory, std::ptr::null()) };
            }
            return None;
        }
        windows.push((base, memory));
        if base + size >= SPACE.1 as u64 {
            break;
        }
        base += ADDRESSED_STRIDE;
    }
    Some((windows, kind))
}

fn address_buffers(ctx: &crate::vk::VkContext, windows: &[(u64, u64)]) -> Result<Vec<u64>, String> {
    use crate::vk::ffi::*;
    let mut buffers = Vec::new();
    let destroy = |buffers: &[u64]| {
        for &b in buffers {
            unsafe { (ctx.dev.destroy_buffer)(ctx.device, b, std::ptr::null()) };
        }
    };
    for &(at, memory) in windows {
        let Some(buffer) = addressed_buffer(ctx, window_size(at)) else {
            destroy(&buffers);
            return Err(format!("no buffer at {at:#x}"));
        };
        buffers.push(buffer);
        let bound = unsafe { (ctx.dev.bind_buffer_memory)(ctx.device, buffer, memory, 0) };
        let address_info = VkBufferDeviceAddressInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            pNext: std::ptr::null(),
            buffer,
        };
        let address = if bound == VK_SUCCESS {
            unsafe { (ctx.dev.get_buffer_device_address)(ctx.device, &address_info) }
        } else {
            0
        };
        if address != at {
            destroy(&buffers);
            return Err(format!("bound {bound}, buffer for {at:#x} at {address:#x}"));
        }
    }
    Ok(buffers)
}

pub fn identity_type() -> Option<u32> {
    get().filter(|um| !um.identity.0.is_empty()).map(|um| um.identity.1)
}

fn window_size(base: u64) -> u64 {
    ADDRESSED_SIZE.min(SPACE.1 as u64 - base)
}

fn identity_window(um: &Um, at: u64, len: u64) -> Option<usize> {
    let end = at.checked_add(len)?;
    let windows = &um.identity.0;
    let i = windows.partition_point(|&(base, _)| base <= at).checked_sub(1)?;
    (i.saturating_sub(1)..=i).find(|&k| at >= windows[k].0 && end <= windows[k].0 + window_size(windows[k].0))
}

pub fn identity_memory_at(at: u64, len: u64) -> Option<(u64, u64, u32)> {
    let um = get()?;
    let (base, memory) = um.identity.0[identity_window(um, at, len)?];
    Some((memory, at - base, um.identity.1))
}

/// The title address of `offset` in `memory`, when `memory` is an identity window.
pub(crate) fn identity_address_of(memory: u64, offset: u64) -> Option<u64> {
    let um = get()?;
    um.identity.0.iter().find(|&&(_, window)| window == memory).and_then(|&(base, _)| base.checked_add(offset))
}

pub fn transfer_buffer_at(at: u64, len: u64) -> Option<(u64, u64)> {
    let um = get()?;
    if um.identity.0.is_empty() {
        return um.door.transfer_buffer(at, len);
    }
    identity_buffer(um, at, len)
}

pub fn identity_buffer_at(at: u64, len: u64) -> Option<(u64, u64)> {
    identity_buffer(get()?, at, len)
}

fn identity_buffer(um: &Um, at: u64, len: u64) -> Option<(u64, u64)> {
    let k = identity_window(um, at, len)?;
    um.addressed.get(k).map(|&buffer| (buffer, at - um.identity.0[k].0))
}

/// The buffer that shows the card `len` bytes of the title's memory at `at`, and their offset in it.
pub fn title_buffer_at(at: u64, len: u64) -> Option<(u64, u64)> {
    identity_buffer_at(at, len).or_else(|| {
        let arena = get()?.door.arena().filter(|arena| shared() && at.checked_add(len).is_some_and(|end| end <= arena.span()))?;
        arena.buffers().place(at, len).ok()
    })
}

#[derive(Clone, Copy)]
pub struct CardView {
    origin: u64,
    span: u64,
    pieces: crate::vk::arena::Pieces,
}

impl CardView {
    pub fn now() -> Option<Self> {
        let arena = get()?.door.arena()?;
        Some(Self { origin: arena.origin(), span: arena.span(), pieces: arena.buffers() })
    }

    #[inline]
    pub fn reach(&self, at: u64, len: u64) -> Option<(u64, u64, u64)> {
        let offset = at.checked_sub(self.origin).filter(|&offset| offset < self.span)?;
        self.pieces.reach(offset, len.min(self.span - offset))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    Card,
    ReleasedImage,
    Host,
    LinearReadback,
    Tables,
}

/// Each mark's address, length and where it is kept, by id.
type Marks = BTreeMap<u64, (usize, usize, Keep)>;

static MARKS: Mutex<(u64, Marks)> = Mutex::new((0, BTreeMap::new()));
static TICK: AtomicU32 = AtomicU32::new(1);
/// Title address ranges whose memory another owner places, `(at, len)`: residency never moves the pages shown
/// there to the card, and sends back the ones it put there ([`placed_by_owner`]).
static OWNED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// `[at, at + len)` is placed by its owner, not by residency: the NV05 pager's windows with placed chunks in
/// card memory, where window A is the RAM the CPU reads and window B's card memory is bound and filled by the
/// pager. A page shown there stays where its pool put it; one residency moved to the card goes back to RAM.
pub fn placed_by_owner(at: usize, len: usize) {
    if len != 0 {
        lock(&OWNED).push((at, len));
    }
}

pub(crate) fn tick() -> u32 {
    TICK.load(Ordering::Relaxed)
}
static PRESSED: AtomicBool = AtomicBool::new(false);

pub fn pressed() -> bool {
    PRESSED.load(Ordering::Relaxed)
}
const RESIDENCY_PERIOD: std::time::Duration = std::time::Duration::from_millis(100);
const HELD_AT_MOST: std::time::Duration = std::time::Duration::from_secs(6);
const HELD_PASSES: usize = 4;
const HELD_MOVES_AT_MOST: std::time::Duration = std::time::Duration::from_millis(500);
const CODE_RESIDENCY_PERIOD: std::time::Duration = std::time::Duration::from_secs(1);
const RESIDENCY_URGENT_STEP: u64 = 128 << 20;
const ORDERED_BATCH: usize = 32;
const UNHURRIED_BATCH: usize = 8;
const RECENT_TICKS: u32 = 20;
const IDLE_TICKS: u32 = 200;
static KEEP_FREE: AtomicU64 = AtomicU64::new(0);
static RESIDENCY_RESERVE: AtomicU64 = AtomicU64::new(0);
static TIGHT: AtomicBool = AtomicBool::new(false);

pub(crate) fn tight() -> bool {
    TIGHT.load(Ordering::Relaxed)
}

static KEPT_FROM_CARD: [AtomicU64; PAGES / 64] = [const { AtomicU64::new(0) }; PAGES / 64];
static KEEPS_FROM_CARD: AtomicBool = AtomicBool::new(false);

pub fn keep_from_card(at: usize, len: usize, kept: bool) {
    mark(&KEPT_FROM_CARD, at, len, kept);
    if kept {
        KEEPS_FROM_CARD.store(true, Ordering::Relaxed);
    }
}

#[inline]
pub fn given(what: &str, at: u64, len: u64) {
    if KEEPS_FROM_CARD.load(Ordering::Relaxed) && any_marked(&KEPT_FROM_CARD, at as usize, len as usize) {
        crate::cpu_only::kept_from_card(what, at, len);
    }
}

pub fn used(what: &str, at: u64, len: u64) {
    given(what, at, len);
    if crate::cpu_only::REGISTRY.touches(at as usize, len as usize) {
        crate::cpu_only::reached(what, at, len);
    }
    stamp(at, len);
}

/// [`used`] for a range [`reach`] already checked against cpu-only memory.
pub fn stamp(at: u64, len: u64) {
    let at = at as usize;
    if !(SPACE.0..SPACE.1).contains(&at) {
        return;
    }
    let range = pages(at, (len.max(1) as usize).min(SPACE.1 - at));
    let (first, end) = (range.start, range.end);
    for (offset, word) in USED[first / 64..end.div_ceil(64)].iter().enumerate() {
        let base = (first / 64 + offset) * 64;
        let lo = first.saturating_sub(base);
        let hi = (end - base).min(64);
        let mask = (u64::MAX << lo) & (u64::MAX >> (64 - hi));
        if word.load(Ordering::Relaxed) & mask != mask {
            word.fetch_or(mask, Ordering::Relaxed);
        }
    }
}

pub fn keep(at: usize, len: usize, keep: Keep) -> u64 {
    let mut marks = lock(&MARKS);
    marks.0 += 1;
    let id = marks.0;
    marks.1.insert(id, (at, len, keep));
    id
}

pub fn keep_on_card(at: usize, len: usize) -> u64 {
    keep(at, len, Keep::Card)
}

pub fn released_images(ids: &[u64], released: bool) {
    if ids.is_empty() {
        return;
    }
    let mut marks = lock(&MARKS);
    for id in ids {
        if let Some((_, _, keep)) = marks.1.get_mut(id) {
            *keep = if released { Keep::ReleasedImage } else { Keep::Card };
        }
    }
}

pub fn unkeep(id: u64) {
    lock(&MARKS).1.remove(&id);
}

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Account {
    pub card: u64,
    pub ram: u64,
    pub ram_paged_in_driver_heap: u64,
    pub ram_without_title_view: u64,
    pub given: u64,
    pub let_go: u64,
    pub vulkan_card: u64,
    pub vulkan_ram: u64,
    pub live_vulkan_card: u64,
    pub live_vulkan_ram: u64,
    /// Pages no pool holds yet or any more ([`UNPOOLED`]), asked for the card and in RAM: in none
    /// of the above. The kernel holds anything from none to all of them, the card's in VRAM or GTT.
    pub unpooled_card: u64,
    pub unpooled_ram: u64,
    pub plain: u64,
}

/// A pool of pages' bytes on the card and in RAM, as [`account_pages`] has them; given pages are in
/// neither.
fn unpooled_pages(pool: &Pool) -> (u64, u64) {
    let mut a = Account::default();
    account_pages(&mut a, pool);
    (a.card, a.ram)
}

fn account_pages(a: &mut Account, pool: &Pool) {
    for (i, page) in pool.pages.iter().enumerate() {
        let bytes = GRAIN.min(pool.bytes - i as u64 * GRAIN);
        if page.gone {
            a.given += bytes;
        } else if page.card {
            a.card += bytes;
        } else {
            a.ram += bytes;
            if pool.origin == Origin::TitlePages && !page.had_title_view {
                a.ram_without_title_view += bytes;
            }
        }
    }
}

fn account_pool(a: &mut Account, pool: &Pool) {
    let (bytes, paged) = (pool.bytes, pool.paged());
    if pool.plain() {
        a.plain += bytes;
        return;
    }
    if !paged {
        if pool.vram {
            a.vulkan_card += bytes;
        } else {
            a.vulkan_ram += bytes;
        }
    }
    if pool.dead {
        a.let_go += bytes;
        return;
    }
    if paged {
        account_pages(a, pool);
    } else if pool.vram {
        a.card += bytes;
        a.live_vulkan_card += bytes;
    } else {
        a.ram += bytes;
        a.live_vulkan_ram += bytes;
    }
}

pub(crate) fn accounts() -> [Account; ORIGINS.len()] {
    let mut out = [Account::default(); ORIGINS.len()];
    let Some(um) = initialized() else {
        return out;
    };
    let state = um.state();
    for (a, unpooled) in out.iter_mut().zip(&UNPOOLED) {
        a.unpooled_ram = unpooled[0].load(Ordering::Relaxed);
        a.unpooled_card = unpooled[1].load(Ordering::Relaxed);
    }
    for pool in state.pools.iter().flatten() {
        account_pool(&mut out[origin_index(pool.origin)], pool);
    }
    out
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Placed {
    pub card: u64,
}

pub fn placed(at: usize, len: usize) -> Placed {
    let card = get().map_or(0, |um| {
        let mut lives = Lives::default();
        lives_in(&um.state(), 0, at, len, &mut lives, &mut Vec::new());
        lives.vram
    });
    Placed { card }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Under {
    pub pool: u32,
    pub offset: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Backing {
    Pool(u32),
    Redirect(u64),
    Place,
}

struct Named {
    parts: SmallVec<[(Backing, u64, u64); 1]>,
    lost: bool,
    round: u32,
}

#[derive(Default)]
pub struct Names {
    seq: u64,
    renamed: u64,
    round: u32,
    held: FastMap<(u64, u64), Named>,
}

const NAMES_KEPT: u32 = 256;

pub fn moved(seq: u64, ranges: &[(u64, u64)]) -> bool {
    let Some(um) = initialized() else { return false };
    if CHANGED.load(Ordering::Acquire) == seq {
        return false;
    }
    let Some(changed) = um.state().changed_since(seq) else { return true };
    ranges.iter().any(|&range| meets(&changed, range))
}

fn meets(changed: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    changed.get(changed.partition_point(|span| span.1 <= start)).is_some_and(|span| span.0 < end)
}

impl Names {
    pub fn seq(&self) -> u64 {
        self.seq
    }

    pub fn renamed(&self) -> u64 {
        self.renamed
    }

    pub fn of(
        &mut self,
        ranges: &[(u64, u64)],
        parts: &mut Vec<(usize, Backing, u64, u64)>,
        lost: &mut Vec<usize>,
        limit: usize,
    ) -> bool {
        let Some(um) = initialized() else { return false };
        (parts.clear(), lost.clear());
        parts.reserve(ranges.len().min(limit));
        let mut held = None;
        if self.seq != CHANGED.load(Ordering::Acquire) {
            self.follow(held.get_or_insert_with(|| um.state()));
        }
        self.renamed = RENAMED.load(Ordering::Relaxed);
        self.round = self.round.wrapping_add(1);
        let round = self.round;
        if round.is_multiple_of(NAMES_KEPT) {
            self.held.retain(|_, named| round.wrapping_sub(named.round) < NAMES_KEPT);
        }
        for (i, &range) in ranges.iter().enumerate() {
            let named = self.held.entry(range).or_insert_with(|| name_range(held.get_or_insert_with(|| um.state()), range));
            named.round = round;
            if parts.len() + named.parts.len() > limit {
                return false;
            }
            parts.extend(named.parts.iter().map(|&(backing, offset, bytes)| (i, backing, offset, bytes)));
            if named.lost {
                lost.push(i);
            }
        }
        true
    }

    fn follow(&mut self, state: &State) {
        if self.seq == state.seq {
            return;
        }
        match state.changed_since(self.seq) {
            Some(changed) => self.held.retain(|&range, _| !meets(&changed, range)),
            None => self.held.clear(),
        }
        self.seq = state.seq;
    }
}

fn name_range(state: &State, (start, end): (u64, u64)) -> Named {
    let mut named = Named { parts: SmallVec::new(), lost: false, round: 0 };
    let (at, end) = (start as usize, end as usize);
    if end <= at {
        named.lost = true;
        return named;
    }
    let mut put = |backing: Backing, offset: u64, bytes: u64| match named.parts.last_mut() {
        Some((held, from, len)) if *held == backing && from.wrapping_add(*len) == offset => *len += bytes,
        _ => named.parts.push((backing, offset, bytes)),
    };
    for (lo, hi, id, offset) in views_over(&state.views, at, end) {
        let pool = state.pools.get(id as usize).and_then(Option::as_ref);
        let (mut from, to) = (offset, offset + (hi - lo) as u64);
        while from < to {
            let next = (from / PLACE * PLACE + PLACE).min(to);
            match pool.and_then(|pool| pool.named(from)) {
                Some(name) => put(Backing::Place, name, next - from),
                None => put(Backing::Pool(id), from, next - from),
            }
            from = next;
        }
    }
    if state.kept.is_empty() {
        return named;
    }
    let previous = state.kept.range(..at).next_back();
    for (&base, kept) in previous.into_iter().chain(state.kept.range(at..end)) {
        let (lo, hi) = (at.max(base), end.min(base + kept.len));
        if lo >= hi {
            continue;
        }
        if !kept.shown || kept.broken {
            named.lost = true;
            break;
        }
        put(Backing::Redirect(kept.memory), kept.offset + (lo - base) as u64, (hi - lo) as u64);
    }
    named
}

pub fn keeps_views() -> bool {
    initialized().is_some()
}

pub fn pages_at_each(at: &[u64]) -> Vec<Option<Under>> {
    let Some(um) = get() else {
        return vec![None; at.len()];
    };
    let state = um.state();
    at.iter().map(|&at| pages_in(&state.views, at as usize).map(|(pool, offset)| Under { pool, offset })).collect()
}

fn pages_in(views: &ViewMap, at: usize) -> Option<(u32, u64)> {
    let (&start, &(bytes, id, offset)) = views.range(..=at).next_back()?;
    (at - start < bytes).then(|| (id, offset + (at - start) as u64))
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Lives {
    pub vram: u64,
    pub gtt: u64,
    pub ram: u64,
    pub nowhere: u64,
}

pub fn lives_each(ranges: &[(usize, usize)]) -> Vec<Lives> {
    let mut out = vec![Lives::default(); ranges.len()];
    let mut gaps: Vec<(usize, usize, usize)> = Vec::new();
    match get() {
        Some(um) => {
            let state = um.state();
            for (index, &(at, len)) in ranges.iter().enumerate() {
                lives_in(&state, index, at, len, &mut out[index], &mut gaps);
            }
        }
        None => gaps.extend(ranges.iter().enumerate().map(|(index, &(at, len))| (index, at, len))),
    }
    let seen = identity_type().is_some();
    for (index, at, len) in gaps {
        let ram = if seen && !crate::cpu_only::REGISTRY.touches(at, len) { shown_bytes(at, len) } else { 0 };
        out[index].ram += ram;
        out[index].nowhere += len as u64 - ram;
    }
    out
}

fn shown_bytes(at: usize, len: usize) -> u64 {
    let end = at.saturating_add(len);
    let mut page = at & !(K64 - 1);
    let mut bytes = 0;
    while page < end {
        let next = page.saturating_add(K64);
        if pengvin_linux::mem::shown_any(page, K64) {
            bytes += (next.min(end) - page.max(at)) as u64;
        }
        page = next;
    }
    bytes
}

fn kept_over(kept: &BTreeMap<usize, KeptCpu>, at: usize, end: usize) -> usize {
    let first = kept.range(..at).next_back();
    first
        .into_iter()
        .chain(kept.range(at..end))
        .filter(|(_, kept)| kept.shown && !kept.broken)
        .map(|(&base, kept)| (base + kept.len).min(end).saturating_sub(base.max(at)))
        .sum()
}

fn lives_in(state: &State, index: usize, at: usize, len: usize, lives: &mut Lives, gaps: &mut Vec<(usize, usize, usize)>) {
    let end = at.saturating_add(len);
    let mut done = at;
    for (lo, hi, id, offset) in views_over(&state.views, at, end) {
        if lo > done {
            gaps.push((index, done, lo - done));
        }
        done = hi;
        let kept = kept_over(&state.kept, lo, hi);
        if kept == hi - lo {
            lives.vram += kept as u64;
            continue;
        }
        let Some(Some(pool)) = state.pools.get(id as usize) else {
            lives.nowhere += (hi - lo) as u64;
            continue;
        };
        if pool.plain() {
            lives.ram += (hi - lo) as u64;
            continue;
        }
        if !pool.paged() {
            if pool.vram {
                lives.vram += (hi - lo) as u64;
            } else {
                lives.gtt += (hi - lo) as u64;
            }
            continue;
        }
        each_page(offset, (hi - lo) as u64, |page, lo, hi| match pool.pages.get(page as usize) {
            Some(page) if page.card => lives.vram += hi - lo,
            Some(_) => lives.gtt += hi - lo,
            None => lives.nowhere += hi - lo,
        });
    }
    if end > done {
        gaps.push((index, done, end - done));
    }
}

fn residency() {
    let mut mirror = Mirror::default();
    let mut load = Load::default();
    let mut pace = Pace::default();
    loop {
        arena::pause(RESIDENCY_PERIOD);
        TICK.fetch_add(1, Ordering::Relaxed);
        if !PATIENT_MOVES.on() {
            pace = Pace::default();
        }
        if let Some(um) = get()
            && let Some(moves) = um.settle_residency(&mut mirror, &mut load, &pace)
        {
            um.carry(&moves, &mut mirror, &mut load, &mut pace);
        }
    }
}

#[derive(Clone, Copy)]
struct Run {
    card: bool,
    forecast: bool,
    id: u32,
    name: binds::Name,
    offset: u64,
    len: u64,
    /// Sent back to RAM because a keep-cpu redirect covers part of its pages' span.
    kept: bool,
}

struct Moves {
    urgent: bool,
    runs: Vec<Run>,
}

#[derive(Clone, Copy, Default)]
struct Outcome {
    moved: bool,
    busy: bool,
    full: bool,
}

impl Outcome {
    fn failed(self) -> bool {
        self.busy || self.full
    }
}

fn idle_by(until: std::time::Instant) -> bool {
    use crate::console_side::quiet;
    loop {
        if quiet(std::time::Duration::ZERO) {
            return true;
        }
        let left = until.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() || !quiet(left) {
            return false;
        }
    }
}

fn tell_busy(times: u32, runs: &[Run], waited: std::time::Duration, card: Card) {
    if times < 4 || !times.is_power_of_two() {
        return;
    }
    tracing::info!(
        times,
        onto_card = runs.first().is_some_and(|run| run.card),
        mb = runs.iter().map(|run| run.len).sum::<u64>() >> 20,
        waited_ms = waited.as_millis() as u64,
        idle = card.idle,
        queued = card.queues,
        "unified memory residency: the card stayed busy, so these pages wait where they are"
    );
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Reach {
    ReleasedImage,
    Shown,
    Host,
    Card,
    LinearReadback,
    Kept,
    Tables,
}

type Reached = (Reach, u64, u64);

#[derive(Default)]
struct Mirror {
    pressure: nvk::Pressure,
    seq: Option<u64>,
    snapshot: Snapshot,
    dirty: Vec<(usize, usize)>,
    stale: Vec<usize>,
}

impl Mirror {
    fn sync(&mut self, state: &State) {
        self.snapshot.pools.resize_with(state.pools.len(), || None);
        for (slot, pool) in self.snapshot.pools.iter_mut().zip(&state.pools) {
            let Some(pool) = pool.as_ref().filter(|p| p.paged() && !p.dead) else {
                *slot = None;
                continue;
            };
            let mut pages = slot.take().map_or_else(Vec::new, |p| p.3);
            pages.clone_from(&pool.pages);
            *slot = Some((pool.want_card, pool.bytes, pool.name, pages, pool.origin));
        }
        self.snapshot.kept.clear();
        self.snapshot.kept.extend(
            state.kept.iter().filter(|(_, kept)| !kept.broken).map(|(&at, kept)| (at, kept.len)),
        );
        if self.seq == Some(state.seq) {
            return;
        }
        let first = state.changed.front().map_or(u64::MAX, |&(seq, _, _)| seq);
        match self.seq {
            Some(seq) if seq.saturating_add(1) >= first => {
                self.dirty.clear();
                self.dirty.extend(
                    state.changed.iter().skip((seq + 1 - first) as usize)
                        .map(|&(_, at, len)| (at, at.saturating_add(len.max(1)))),
                );
                self.dirty.sort_unstable();
                let mut changes = self.dirty.iter().copied().peekable();
                while let Some((lo, mut hi)) = changes.next() {
                    while let Some((_, end)) = changes.next_if(|&(start, _)| start <= hi) {
                        hi = hi.max(end);
                    }
                    Self::refresh(&mut self.snapshot.views, &state.views, (lo, hi), &mut self.stale);
                }
            }
            _ => self.snapshot.views.clone_from(&state.views),
        }
        self.seq = Some(state.seq);
    }

    fn refresh(views: &mut ViewMap, from: &ViewMap, mut span: (usize, usize), stale: &mut Vec<usize>) {
        loop {
            let wider = spread(views, spread(from, span));
            if wider == span {
                break;
            }
            span = wider;
        }
        let (lo, hi) = span;
        stale.extend(views.range(lo..hi).map(|(&at, _)| at));
        for at in stale.drain(..) {
            views.remove(&at);
        }
        views.extend(from.range(lo..hi).map(|(&at, &view)| (at, view)));
    }
}

type PoolSnapshot = Option<(bool, u64, binds::Name, Vec<Page>, Origin)>;

fn card_bytes(pools: &[PoolSnapshot]) -> u64 {
    pools
        .iter()
        .flatten()
        .map(|(_, bytes, _, pages, _)| {
            pages
                .iter()
                .enumerate()
                .filter(|(_, page)| page.card && !page.gone)
                .map(|(i, _)| GRAIN.min(*bytes - i as u64 * GRAIN))
                .sum::<u64>()
        })
        .sum()
}

fn spread(views: &ViewMap, (lo, hi): (usize, usize)) -> (usize, usize) {
    let lo = views.range(..lo).next_back().filter(|&(&start, view)| start + view.0 > lo).map_or(lo, |(&start, _)| start);
    let hi = views.range(lo..hi).next_back().map_or(hi, |(&start, view)| hi.max(start + view.0));
    (lo, hi)
}

fn take_used() -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, word) in USED.iter().enumerate() {
        if word.load(Ordering::Relaxed) == 0 {
            continue;
        }
        let mut bits = word.swap(0, Ordering::Relaxed);
        while bits != 0 {
            let at = (i * 64 + bits.trailing_zeros() as usize) << 16;
            match runs.last_mut() {
                Some((start, len)) if *start + *len == at => *len += K64,
                _ => runs.push((at, K64)),
            }
            bits &= bits - 1;
        }
    }
    runs
}

fn used_pages(views: &ViewMap, runs: &[(usize, usize)]) -> Vec<(u32, u64, u64)> {
    runs.iter()
        .flat_map(|&(at, len)| views_over(views, at, at + len).map(|(lo, hi, id, offset)| (id, offset, (hi - lo) as u64)))
        .collect()
}

#[derive(Clone, Copy, Default)]
struct PageReach {
    head: usize,
    marked: u64,
    kept: bool,
    readback: bool,
    tables: bool,
    released: bool,
    shown: bool,
    full: bool,
}

impl PageReach {
    fn class(
        self,
        want_card: bool,
        span: (u64, u64),
        spans: &[(usize, Reached)],
        here: &mut Vec<Reached>,
        union: &mut Vec<(u64, u64)>,
    ) -> u8 {
        if self.released {
            return 2 * u8::from(self.full || self.marked != 0 || self.kept);
        }
        if self.full {
            return 2;
        }
        if !want_card && self.marked < span.1 - span.0 {
            return 0;
        }
        if self.marked == 0 || (want_card && !self.shown) {
            return u8::from(self.shown);
        }
        here.clear();
        let mut next = self.head;
        while next != 0 {
            let (prev, part) = spans[next - 1];
            here.push(part);
            next = prev;
        }
        here.sort_unstable();
        if !want_card {
            return 2 * u8::from(within_reached([span], here, union));
        }
        let (shown, host) = here.split_at(here.partition_point(|r| r.0 == Reach::Shown));
        u8::from(!within_reached(
            shown.iter().map(|r| (r.1, r.2)),
            host,
            union,
        ))
    }
}

fn within_reached(parts: impl IntoIterator<Item = (u64, u64)>, by: &[Reached], union: &mut Vec<(u64, u64)>) -> bool {
    union.clear();
    for &(_, lo, hi) in by {
        match union.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => union.push((lo, hi)),
        }
    }
    parts.into_iter().all(|(lo, hi)| {
        let i = union.partition_point(|&(start, _)| start <= lo);
        i > 0 && union[i - 1].1 >= hi
    })
}

#[derive(Clone, Copy)]
struct Pick {
    class: u8,
    forecast: bool,
    priority: i8,
    last: u32,
    id: u32,
    page: u32,
    bytes: u64,
}

#[derive(Default)]
struct Snapshot {
    /// Live paged pools: `(want_card, bytes, name, pages, origin)`.
    pools: Vec<PoolSnapshot>,
    views: ViewMap,
    /// Keep-cpu redirects not broken, `(at, len)`: the card reads memory of ours there, the CPU the pools' pages.
    kept: Vec<(usize, usize)>,
    /// Ranges another owner places ([`placed_by_owner`]): their pages are left as the redirects' are.
    owned: Vec<(usize, usize)>,
}

/// What one residency pass decides.
#[derive(Default)]
struct Picked {
    /// Card pages of pools that start in RAM, so residency put them there, sent back because a keep-cpu redirect
    /// covers part of their span: the card reads other memory there and the CPU would read them over the BAR.
    kept_down: Vec<Pick>,
    traded_down: Vec<Pick>,
    traded_up: Vec<Pick>,
    down: Vec<Pick>,
    relief: usize,
    up: Vec<Pick>,
    /// RAM pages marks or use would have moved to the card, left in RAM for a keep-cpu redirect over their span.
    refused: Vec<Pick>,
    left_out: bool,
    put_off: bool,
    deferred: u64,
    waits: u64,
    cold_waits: u64,
    room: u64,
}

impl Picked {
    /// Leaves only the moves that correctness asks for. On a card that shares the machine's RAM a page reads as
    /// fast from either side, and the driver would make room in a full carve-out by evicting something else.
    fn stay(&mut self) {
        self.traded_down.clear();
        self.traded_up.clear();
        self.down.clear();
        self.up.clear();
        self.relief = 0;
        self.left_out = false;
        self.put_off = false;
        self.deferred = 0;
        self.waits = 0;
        self.cold_waits = 0;
    }
}

/// Each `(pool, page)` that a view under `[at, at + len)` shows, part of it or all.
fn pages_under(views: &ViewMap, at: usize, len: usize, mut f: impl FnMut(u32, u32, u64, u64)) {
    for (lo, hi, id, offset) in views_over(views, at, at.saturating_add(len)) {
        each_page(offset, (hi - lo) as u64, |page, lo, hi| f(id, page, lo, hi));
    }
}

/// Which pages residency moves this pass. `free` and `reserve` are the card heap's free bytes and the room it
/// keeps; with `urgent` the pages marks keep on the card may go back to RAM too.
fn pick_moves(
    snapshot: &Snapshot,
    marks: &[(usize, usize, Keep)],
    tick: u32,
    free: u64,
    reserve: u64,
    held: u64,
    urgent: bool,
    ram_room: i64,
    streamed: u64,
) -> Picked {
    pick_moves_with_available(snapshot, marks, tick, free, reserve, held, urgent, ram_room, streamed, pengvin_linux::mem::available)
}

fn pick_moves_with_available(
    snapshot: &Snapshot,
    marks: &[(usize, usize, Keep)],
    tick: u32,
    free: u64,
    reserve: u64,
    held: u64,
    urgent: bool,
    ram_room: i64,
    streamed: u64,
    available_ram: impl FnOnce() -> usize,
) -> Picked {
    thread_local! {
        static REACHES: std::cell::RefCell<Reaches> = const {
            std::cell::RefCell::new(Reaches { coverage: Vec::new(), spans: Vec::new(), on_card: Vec::new() })
        };
    }
    REACHES.with_borrow_mut(|reaches| {
        pick_moves_in(reaches, snapshot, marks, tick, free, reserve, held, urgent, ram_room, streamed, available_ram)
    })
}

struct Reaches {
    coverage: Vec<PageReach>,
    spans: Vec<(usize, Reached)>,
    on_card: Vec<(u32, u32)>,
}

fn pick_moves_in(
    Reaches { coverage, spans, on_card }: &mut Reaches,
    snapshot: &Snapshot,
    marks: &[(usize, usize, Keep)],
    tick: u32,
    free: u64,
    reserve: u64,
    held: u64,
    urgent: bool,
    ram_room: i64,
    streamed: u64,
    available_ram: impl FnOnce() -> usize,
) -> Picked {
    let policy = nvk::Policy::current();
    let live = |id: u32| snapshot.pools.get(id as usize).and_then(Option::as_ref);
    let mut starts = Vec::with_capacity(snapshot.pools.len());
    let mut settled = Vec::with_capacity(snapshot.pools.len());
    let mut total = 0;
    for pool in &snapshot.pools {
        starts.push(total);
        settled.push(pool.as_ref().is_some_and(|p| p.0 && p.3.iter().all(|page| page.card || page.gone)));
        if let Some((_, _, _, pages, _)) = pool {
            total += pages.len();
        }
    }
    coverage.clear();
    coverage.resize(total, PageReach::default());
    spans.clear();
    on_card.clear();
    let add = |coverage: &mut [PageReach], spans: &mut Vec<(usize, Reached)>, id: u32, page: u32, reach: Reach, lo: u64, hi: u64| {
        let Some((want_card, bytes, _, pages, origin)) = live(id) else {
            return;
        };
        if page as usize >= pages.len() || pages[page as usize].gone {
            return;
        }
        let index = starts[id as usize] + page as usize;
        let c = &mut coverage[index];
        if reach == Reach::Kept {
            c.kept = true;
            return;
        }
        let whole = lo == u64::from(page) * GRAIN && hi == (lo + GRAIN).min(*bytes);
        if reach == Reach::Tables {
            c.tables |= whole;
            return;
        }
        let reach = match reach {
            Reach::ReleasedImage if whole && *origin == Origin::Images => {
                c.released = true;
                return;
            }
            Reach::ReleasedImage => Reach::Card,
            Reach::LinearReadback => {
                c.readback |= *want_card && *origin == Origin::TitleCommitted;
                Reach::Card
            }
            _ => reach,
        };
        if c.full {
            return;
        }
        match reach {
            Reach::Card if *want_card || whole => {
                c.full = true;
                return;
            }
            Reach::Host if !*want_card => return,
            Reach::Shown => {
                c.shown = true;
                if c.marked == 0 {
                    return;
                }
            }
            _ => c.marked = c.marked.saturating_add(hi - lo),
        }
        spans.push((c.head, (reach, lo, hi)));
        c.head = spans.len();
    };
    for &(at, len, keep) in marks {
        let reach = match keep {
            Keep::LinearReadback if len as u64 <= GRAIN => Reach::LinearReadback,
            Keep::Card | Keep::LinearReadback => Reach::Card,
            Keep::Host => Reach::Host,
            Keep::ReleasedImage => Reach::ReleasedImage,
            Keep::Tables => Reach::Tables,
        };
        pages_under(&snapshot.views, at, len, |id, page, lo, hi| {
            add(coverage, spans, id, page, reach, lo, hi)
        });
    }
    let show = |coverage: &mut [PageReach], spans: &mut Vec<(usize, Reached)>, later: bool| {
        for &(len, id, offset) in snapshot.views.values() {
            if live(id).is_some_and(|p| p.0) && settled[id as usize] == later {
                each_page(offset, len as u64, |page, lo, hi| add(coverage, spans, id, page, Reach::Shown, lo, hi));
            }
        }
    };
    if snapshot.pools.iter().zip(&settled).any(|(pool, settled)| !settled && pool.as_ref().is_some_and(|p| p.0)) {
        show(coverage, spans, false);
    }
    for &(at, len) in snapshot.kept.iter().chain(&snapshot.owned) {
        pages_under(&snapshot.views, at, len, |id, page, _, _| {
            add(coverage, spans, id, page, Reach::Kept, 0, 0)
        });
    }
    let mut here = Vec::<Reached>::new();
    let mut union: Vec<(u64, u64)> = Vec::new();
    let mut picked = Picked::default();
    let mut wanted: Vec<Pick> = Vec::new();
    let mut spare = Vec::new();
    let slack = free.saturating_sub(reserve).saturating_sub(held);
    let tight = slack < RESIDENCY_STEP;
    let advance_room = !urgent && policy.prefetch_limit() != 0 && slack >= policy.prefetch_limit() + GRAIN;
    let mut borrowed = Vec::new();
    for (id, pool) in snapshot.pools.iter().enumerate() {
        let Some((want_card, bytes, _, pages, _)) = pool.as_ref() else {
            continue;
        };
        let id = id as u32;
        // A pool that asked for the card gets its pages back once the card has room again, seen in use or not.
        // The title's committed buffers are read by passes whose use is not noted: sent to RAM in a shortage
        // they looked idle and stayed there after it ended, at about half the frame rate (#2534).
        let home = *want_card && !tight;
        let cold = |page: &Page| streamed != 0 && page.unread_for(tick, IDLE_TICKS);
        for (i, page) in pages.iter().enumerate() {
            if page.gone {
                continue;
            }
            let reach = coverage[starts[id as usize] + i];
            let span = (i as u64 * GRAIN, (i as u64 * GRAIN + GRAIN).min(*bytes));
            let return_to_ram = page.card && !*want_card && page.had_title_view
                && !reach.kept && !reach.readback && !reach.full && reach.marked == 0
                && !urgent && !tight && ram_room > RESIDENCY_STEP as i64
                && (page.how == Asked::Never || tick.wrapping_sub(page.asked) > RECENT_TICKS)
                && page.activity.at(tick).gpu == 0;
            if page.card && !return_to_ram && !reach.tables && (!reach.kept || *want_card) && (!reach.readback || reach.kept) {
                on_card.push((id, i as u32));
                continue;
            }
            let class = if page.card { 0 } else { reach.class(*want_card, span, spans, &mut here, &mut union) };
            let home = home && !reach.released && !reach.tables && !cold(page);
            let relieves = !page.card && ram_room < 0;
            if !page.card && class == 0 && !home && !relieves {
                continue;
            }
            let forecast = advance_room && class == 1 && !reach.kept && !reach.readback && policy.follows(pages, i, tick);
            let priority = policy.priority(page, tick);
            let pick = Pick {
                class,
                forecast,
                priority,
                last: page.last,
                id,
                page: i as u32,
                bytes: span.1 - span.0,
            };
            if reach.tables {
                if page.card {
                    picked.kept_down.push(pick);
                }
                continue;
            }
            if return_to_ram {
                borrowed.push(pick);
                continue;
            }
            let would_want = home || forecast || class == 2 || (class == 1 && tick.wrapping_sub(page.last) <= RECENT_TICKS);
            if reach.kept {
                if !page.card {
                    if would_want {
                        picked.refused.push(pick);
                    }
                    continue;
                }
                if !*want_card {
                    picked.kept_down.push(pick);
                    continue;
                }
            }
            if reach.readback && !reach.kept {
                if page.card {
                    picked.kept_down.push(pick);
                }
                continue;
            }
            picked.left_out |= class != 0;
            if class != 0 && *want_card {
                if class != 2 && page.unread_for(tick, IDLE_TICKS) {
                    picked.cold_waits += pick.bytes;
                } else {
                    picked.waits += pick.bytes;
                }
            }
            if would_want {
                let just_evicted = matches!(page.how, Asked::Forced | Asked::QueuesIdle)
                    && tick.wrapping_sub(page.asked) <= RECENT_TICKS;
                if tight && class == 1 && !forecast && (priority < 0 || (just_evicted && priority < 2)) {
                    picked.deferred += pick.bytes;
                    continue;
                }
                wanted.push(pick);
            } else if relieves {
                spare.push((page.had_title_view, pick));
            }
        }
    }
    if wanted.is_empty() && spare.is_empty() && borrowed.is_empty() && picked.kept_down.is_empty() && free >= reserve && slack >= streamed {
        picked.room = slack;
        return picked;
    }
    if settled.contains(&true) {
        show(coverage, spans, true);
    }
    let step = if urgent { RESIDENCY_URGENT_STEP } else { RESIDENCY_STEP };
    let mut room = free as i64 - reserve as i64;
    let mut ram = ram_room;
    let mut moved = 0u64;
    picked.kept_down.sort_unstable_by_key(|p| (p.id, p.page));
    let mut required = 0;
    for p in &picked.kept_down {
        if moved + p.bytes > step || ram < p.bytes as i64 {
            break;
        }
        room += p.bytes as i64;
        ram -= p.bytes as i64;
        moved += p.bytes;
        required += 1;
    }
    picked.kept_down.truncate(required);
    let (down, up) = (&mut picked.down, &mut picked.up);
    let mut victims = std::iter::once_with(|| {
        let mut victims: Vec<Pick> = on_card
            .iter()
            .filter_map(|&(id, i)| {
                let (want_card, bytes, _, pages, _) = live(id)?;
                let page = &pages[i as usize];
                let span = (u64::from(i) * GRAIN, (u64::from(i) * GRAIN + GRAIN).min(*bytes));
                let reach = coverage[starts[id as usize] + i as usize];
                Some(Pick {
                    class: reach.class(*want_card, span, spans, &mut here, &mut union),
                    forecast: false,
                    priority: policy.priority(page, tick),
                    last: page.last,
                    id,
                    page: i,
                    bytes: span.1 - span.0,
                })
            })
            .collect();
        victims.sort_unstable_by_key(|p| (p.class, p.priority, p.last));
        victims
    })
    .flatten()
    .peekable();
    let active = |p: &Pick| p.class == 2 || (p.class == 1 && tick.wrapping_sub(p.last) <= RECENT_TICKS);
    wanted.sort_unstable_by_key(|p| std::cmp::Reverse((active(p), p.class, p.forecast, p.priority, p.last)));
    if !urgent && TARGETS_FIRST.on() {
        let mut left = RESIDENCY_STEP;
        wanted.retain(|c| {
            if c.class != 2 || left < 2 * GRAIN || room - held as i64 >= c.bytes as i64 {
                return true;
            }
            let Some(p) = victims.next_if(|p| p.class < 2) else { return true };
            left -= p.bytes + c.bytes;
            picked.traded_down.push(p);
            picked.traded_up.push(*c);
            false
        });
    }
    while room < 0 && moved < step {
        let Some(p) = victims.next_if(|p| (p.class < 2 || urgent) && ram >= p.bytes as i64) else {
            break;
        };
        room += p.bytes as i64;
        ram -= p.bytes as i64;
        moved += p.bytes;
        down.push(p);
    }
    picked.relief = down.len();
    if urgent || room < 0 {
        return picked;
    }
    let mut grow = room - held as i64;
    let hot_waits = wanted.first().is_some_and(active);
    if !hot_waits && down.is_empty() && grow < streamed as i64 {
        let (mut near, mut merged) = (Vec::new(), Vec::new());
        let mut cold: Vec<Pick> = on_card
            .iter()
            .filter_map(|&(id, i)| {
                let (want_card, bytes, _, pages, _) = live(id)?;
                let page = &pages[i as usize];
                if page.moving || !page.unread_for(tick, IDLE_TICKS) {
                    return None;
                }
                let span = (u64::from(i) * GRAIN, (u64::from(i) * GRAIN + GRAIN).min(*bytes));
                let reach = coverage[starts[id as usize] + i as usize];
                let class = reach.class(*want_card, span, spans, &mut near, &mut merged);
                (class < 2).then_some(Pick {
                    class, forecast: false, priority: i8::MIN, last: page.last, id, page: i, bytes: span.1 - span.0,
                })
            })
            .collect();
        let mut lack = streamed as i64 - grow;
        if cold.iter().map(|p| p.bytes).sum::<u64>() as i64 >= lack {
            cold.sort_unstable_by_key(|p| p.last);
            for p in cold {
                if lack <= 0 || moved + p.bytes > step || ram < p.bytes as i64 {
                    break;
                }
                lack -= p.bytes as i64;
                ram -= p.bytes as i64;
                moved += p.bytes;
                down.push(p);
            }
        }
    }
    let shared = if hot_waits { 0 } else { streamed.min(grow.max(0) as u64 / 2) as i64 };
    let mut down_room = ram.max(0) as u64;
    if !borrowed.is_empty() {
        let mut left = step - moved;
        let mut active_bytes = 0;
        for p in wanted.iter().take_while(|p| active(p)) {
            if active_bytes + p.bytes > left {
                break;
            }
            active_bytes += p.bytes;
        }
        // Returns run first, before any promotion frees RAM. Keep a full step
        // free on the card for the next pass. Count only whole pages selected
        // for return, since a short promotion can leave a fraction of a page.
        let mut headroom = grow as u64 - step;
        if left > 0 && available_ram() >= (1 << 30) + RESIDENCY_STEP as usize {
            for p in borrowed {
                if p.bytes > left || down_room < p.bytes + RESIDENCY_STEP {
                    break;
                }
                if left <= headroom && left - p.bytes < active_bytes {
                    break;
                }
                left -= p.bytes;
                headroom += p.bytes;
                moved += p.bytes;
                down_room -= p.bytes;
                picked.kept_down.push(p);
            }
        }
    }
    let mut put_off = false;
    let mut advance = policy.prefetch_limit();
    let mut hot_left = false;
    for &c in &wanted {
        if c.forecast && (c.bytes > advance || grow < (c.bytes + GRAIN) as i64) {
            continue;
        }
        if !active(&c) && grow < c.bytes as i64 + shared {
            break;
        }
        if moved + c.bytes > step {
            hot_left = active(&c);
            break;
        }
        let prior = (down.len(), moved);
        let available = grow;
        let mut short = c.bytes as i64 - grow.max(0);
        let mut taken = 0u64;
        while short > 0 {
            // A page going home takes free room only: it has no use to show against a page on the card.
            let earned = c.class == 2 || tick.wrapping_sub(c.last) <= RECENT_TICKS;
            let yields = |p: &Pick| {
                earned
                    && moved + p.bytes + c.bytes <= step
                    && taken + p.bytes <= down_room
                    && (p.class < c.class
                        || (p.class == 1 && c.class == 1 && tick.wrapping_sub(p.last) >= IDLE_TICKS)
                        || (policy.heat && {
                            let reach = coverage[starts[p.id as usize] + p.page as usize];
                            !reach.kept && !reach.readback && !reach.tables && live(c.id).zip(live(p.id)).is_some_and(|(want, old)| {
                                policy.replace(tick, &c, p, &want.3[c.page as usize], &old.3[p.page as usize])
                            })
                        }))
            };
            let Some(p) = victims.next_if(yields) else {
                break;
            };
            short -= p.bytes as i64;
            grow += p.bytes as i64;
            moved += p.bytes;
            taken += p.bytes;
            down.push(p);
        }
        if short > 0 {
            down.truncate(prior.0);
            (grow, moved) = (available, prior.1);
            put_off = held != 0 && available + held as i64 >= c.bytes as i64;
            hot_left = active(&c);
            break;
        }
        grow -= c.bytes as i64;
        moved += c.bytes;
        down_room -= taken;
        ram = ram.saturating_add(c.bytes as i64 - taken as i64);
        if c.forecast {
            advance -= c.bytes;
        }
        up.push(c);
    }
    spare.sort_unstable_by_key(|&(title, p)| (title, p.priority != i8::MIN, p.last));
    for (_, c) in spare {
        if ram >= 0 || moved + c.bytes > step || grow < c.bytes as i64 {
            break;
        }
        grow -= c.bytes as i64;
        moved += c.bytes;
        ram += c.bytes as i64;
        up.push(c);
    }
    picked.room = if hot_left { 0 } else { grow.max(0) as u64 };
    picked.put_off = put_off;
    picked
}

/// The title addresses that views show `[from, to)` of a pool at, as `start-end` (end exclusive), at most four.
fn shown_at(views: impl Iterator<Item = (usize, usize, u64)>, from: u64, to: u64) -> String {
    let mut out: Vec<(u64, u64)> = views
        .filter_map(|(at, bytes, offset)| {
            let (lo, hi) = (from.max(offset), to.min(offset + bytes as u64));
            (lo < hi).then(|| (at as u64 + (lo - offset), at as u64 + (hi - offset)))
        })
        .collect();
    out.sort_unstable();
    let more = out.len().saturating_sub(4);
    let mut text: Vec<String> = out.iter().take(4).map(|(lo, hi)| format!("{lo:#x}-{hi:#x}")).collect();
    if more != 0 {
        text.push(format!("+{more} more"));
    }
    if text.is_empty() { "in no view".to_owned() } else { text.join(" ") }
}

/// One line for a residency pass that left pages in RAM for a keep-cpu redirect over them: the first 64, then each power of two.
fn tell_refused(snapshot: &Snapshot, refused: &[Pick]) {
    static TOLD: AtomicU64 = AtomicU64::new(0);
    let n = TOLD.fetch_add(1, Ordering::Relaxed) + 1;
    if n > 64 && !n.is_power_of_two() {
        return;
    }
    let pages: Vec<String> = refused
        .iter()
        .take(4)
        .map(|p| {
            let origin = snapshot.pools.get(p.id as usize).and_then(Option::as_ref).map(|pool| pool.4);
            let (from, to) = (u64::from(p.page) * GRAIN, u64::from(p.page) * GRAIN + p.bytes);
            let views = snapshot.views.iter().filter(|(_, v)| v.1 == p.id).map(|(&at, &(len, _, offset))| (at, len, offset));
            format!("pool {} page {} {origin:?} class {} at {}", p.id, p.page, p.class, shown_at(views, from, to))
        })
        .collect();
    tracing::info!(
        times = n,
        pages = refused.len(),
        mb = refused.iter().map(|p| p.bytes).sum::<u64>() >> 20,
        first = %pages.join("; "),
        "unified memory residency: pages left in RAM, not moved to the card (refused: kept), a keep-cpu redirect or an owner's range covers their span"
    );
}

fn each_page(offset: u64, len: u64, mut f: impl FnMut(u32, u64, u64)) {
    if len == 0 {
        return;
    }
    let end = offset + len;
    for page in offset / GRAIN..end.div_ceil(GRAIN) {
        let (lo, hi) = ((page * GRAIN).max(offset), ((page + 1) * GRAIN).min(end));
        f(page as u32, lo, hi);
    }
}

fn runs_of_picks(picks: &mut [Pick], card: bool, kept: bool, snapshot: &Snapshot) -> Vec<Run> {
    if !card || !nvk::Policy::current().ordered() {
        picks.sort_unstable_by_key(|p| (p.id, p.page));
    }
    picks
        .iter()
        .filter_map(|p| {
            let pool = snapshot.pools.get(p.id as usize)?.as_ref()?;
            Some(Run {
                card,
                forecast: p.forecast,
                id: p.id,
                name: pool.2,
                offset: u64::from(p.page) * GRAIN,
                len: p.bytes,
                kept,
            })
        })
        .collect()
}

impl Um {
    fn noted_use(&self, mirror: &mut Mirror) {
        let used = take_used();
        mirror.sync(&self.state());
        let snapshot = &mut mirror.snapshot;
        let hits = used_pages(&snapshot.views, &used);
        if hits.is_empty() {
            return;
        }
        let tick = TICK.load(Ordering::Relaxed);
        let mut state = self.state();
        for (id, from, len) in hits {
            let Some(Some((_, _, name, pages, _))) = snapshot.pools.get_mut(id as usize) else {
                continue;
            };
            let Some(Some(pool)) = state.pools.get_mut(id as usize) else {
                continue;
            };
            if pool.name != *name {
                continue;
            }
            each_page(from, len, |index, _, _| {
                let index = index as usize;
                if let (Some(page), Some(sampled)) =
                    (pool.pages.get_mut(index), pages.get_mut(index))
                    && !page.gone
                {
                    if std::mem::take(&mut page.forecast) && tick.wrapping_sub(page.asked) <= RECENT_TICKS {
                        nvk::read(GRAIN.min(pool.bytes - index as u64 * GRAIN));
                    }
                    page.last = tick;
                    page.noted = true;
                    page.activity.note(tick, false);
                    sampled.last = page.last;
                    sampled.noted = true;
                    sampled.activity = page.activity;
                }
            });
        }
    }

    fn graphics_parameters(&self) -> Option<usize> {
        // Splitting the allocation only helps if residency can move its pages to VRAM.
        self.vram?;
        let asked = lock(&ASKED);
        if arena::on_nvk() {
            return asked.graphics_arena().filter(|_| HEAP_PARTS.on());
        }
        asked.parameter_arena(self.ctx.host().menu.rdna, self.ctx.properties.device_type)
    }

    fn settle_residency(&self, mirror: &mut Mirror, load: &mut Load, pace: &Pace) -> Option<Moves> {
        self.noted_use(mirror);
        crate::residency::note_strays(nvk::stray_bytes());
        let snapshot = &mut mirror.snapshot;
        let kind = self.vram?;
        let ctx = self.ctx;
        let heap = ctx.memory_properties.memoryTypes[kind as usize].heapIndex;
        let mut room = ctx.measured_heap(heap)?;
        let physical = crate::d3d12x::accounts::ram_side_budget();
        let headroom = room.headroom;
        let mut free = physical.card_free(room.free);
        if (tight() || free < 2 * headroom || physical.tight() || tick().is_multiple_of(10))
            && crate::console_side::trim_heap(heap, free < headroom)
        {
            room = ctx.measured_heap(heap)?;
            free = physical.card_free(room.free);
        }
        let ours = card_bytes(&snapshot.pools);
        let mut migration = load.migration(free, headroom, ours, tight());
        let ram_room = mirror.pressure.adjust(nvk::Policy::current(), &mut migration, physical, free, ours);
        let Migration { settled, held, mut reserve, urgent, trim, mut keep_free } = migration;
        RESIDENCY_RESERVE.store(reserve, Ordering::Relaxed);
        if let owed @ 1.. = STREAMED_OWED.load(Ordering::Relaxed) {
            let more = (room.least() + owed.min(2 * RESIDENCY_STEP)).saturating_sub(reserve);
            reserve += more;
            keep_free += more;
        }
        TIGHT.store(trim, Ordering::Relaxed);
        KEEP_FREE.store(keep_free, Ordering::Relaxed);
        if reserve > 2 * headroom {
            pengvin_probe::tally!(
                "title memory residency: the card's reserve is raised for dips seen",
                reserve - 2 * headroom
            );
        }
        if urgent {
            pengvin_probe::tally!("title memory residency: an urgent pass", reserve - free);
        } else if free < reserve && settled > free {
            pengvin_probe::tally!(
                "title memory residency: a dip into the card's reserve is waited out",
                settled.min(reserve) - free
            );
        }
        let tick = TICK.load(Ordering::Relaxed);
        let mut marks: Vec<_> = lock(&MARKS).1.values().copied().collect();
        let parameters = self.graphics_parameters();
        if !arena::keep(self, parameters)
            && let Some(base) = parameters.filter(|_| !arena::on_nvk())
        {
            // The busiest compute parameters straddle the 16 and 34 MiB boundaries.
            marks.extend([14, 32].map(|mib| (base + (mib << 20), 4 << 20, Keep::Card)));
        }
        snapshot.owned.clone_from(&lock(&OWNED));
        let streamed = match STREAMED_WAITS.load(Ordering::Relaxed) {
            waits if waits != 0 && STREAMED_FIRST.on() => {
                (room.reserve + waits.max(3 * RESIDENCY_STEP)).saturating_sub(reserve)
            }
            _ => 0,
        };
        let mut picked = pick_moves(snapshot, &marks, tick, settled, reserve, held, urgent, ram_room, streamed);
        if physical.shared_room.is_some() {
            picked.stay();
        }
        STREAMED_ROOM.store(picked.room, Ordering::Relaxed);
        if picked.deferred != 0 {
            pengvin_probe::tally!(
                "title memory residency: promotion bytes deferred for rewrites or recent eviction",
                picked.deferred
            );
        }
        if picked.put_off {
            pengvin_probe::tally!(
                "title memory residency: promotions wait for the others' recent peak",
                held
            );
        }
        PRESSED.store(picked.left_out || free < 2 * reserve, Ordering::Relaxed);
        GEOMETRY_WAITS.store(picked.waits, Ordering::Relaxed);
        GEOMETRY_COLD_WAITS.store(picked.cold_waits, Ordering::Relaxed);
        if !picked.refused.is_empty() {
            tell_refused(snapshot, &picked.refused);
        }
        if !pace.may_grow(tick) {
            picked.up.clear();
            picked.traded_up.clear();
            picked.traded_down.clear();
            picked.down.truncate(picked.relief);
        }
        let mut runs = runs_of_picks(&mut picked.kept_down, false, true, snapshot);
        let together = nvk::Policy::current().busy_batch().max(1);
        for (down, up) in picked.traded_down.chunks_mut(together).zip(picked.traded_up.chunks_mut(together)) {
            runs.extend(runs_of_picks(down, false, false, snapshot));
            runs.extend(runs_of_picks(up, true, false, snapshot));
        }
        runs.extend(runs_of_picks(&mut picked.down, false, false, snapshot));
        runs.extend(runs_of_picks(&mut picked.up, true, false, snapshot));
        (!runs.is_empty()).then_some(Moves { urgent, runs })
    }

    fn carry_held(&self, moves: &Moves, mirror: &mut Mirror, load: &mut Load, pace: &mut Pace) -> bool {
        use std::time::Instant;
        let start = Instant::now();
        let tick = TICK.load(Ordering::Relaxed);
        if !(HELD_MOVES.on() && PATIENT_MOVES.on() && pace.holds(tick, start)) || idle_by(start) {
            return false;
        }
        let mut idle = false;
        let held = crate::console_side::with_lists_held(|| {
            idle = idle_by(start + HELD_AT_MOST);
            if idle {
                pengvin_probe::tally!(
                    "title memory residency: microseconds lists waited for a move to find the card done",
                    start.elapsed().as_micros() as u64
                );
                let moving = Instant::now();
                let worth = moving.duration_since(start).min(HELD_MOVES_AT_MOST);
                self.carry_ordered(moves, pace);
                let mut passes = 1;
                while pace.refusals() == 0 && (passes < HELD_PASSES || moving.elapsed() < worth) {
                    let Some(more) = self.settle_residency(mirror, load, pace) else { break };
                    self.carry_ordered(&more, pace);
                    passes += 1;
                }
            }
        });
        if held {
            let took = start.elapsed();
            pace.held(Instant::now(), took);
            nvk::held(took.as_micros() as u64);
        }
        held
    }

    fn carry_ordered(&self, moves: &Moves, pace: &mut Pace) {
        use crate::console_side::past_card_waits;
        let start = std::time::Instant::now();
        let patient = PATIENT_MOVES.on();
        let queues = QUEUED_MOVES.on() && self.door.queues_moves();
        let unhurried = patient && !moves.urgent;
        let policy = nvk::Policy::current();
        let total = moves.runs.len();
        let mut pending = moves.runs.as_slice();
        while let Some(first) = pending.first() {
            let same = pending.iter().take(ORDERED_BATCH).take_while(|r| r.card == first.card).count();
            let few = same.min(UNHURRIED_BATCH);
            let busy = few.min(policy.busy_batch());
            let window = match (unhurried, queues) {
                (false, _) => std::time::Duration::ZERO,
                (true, true) => RESIDENCY_PERIOD * (total - pending.len() + busy) as u32 / total as u32,
                (true, false) => RESIDENCY_PERIOD,
            };
            let card = Card { idle: idle_by(start + window), queues, urgent: moves.urgent };
            let tick = TICK.load(Ordering::Relaxed);
            if patient && !pace.asks(tick, card) {
                return;
            }
            let count = if unhurried && !card.idle && queues {
                busy
            } else if unhurried && card.idle {
                few
            } else {
                same
            };
            let (batch, rest) = pending.split_at(count);
            pending = rest;
            let place = || {
                let asked = std::time::Instant::now();
                (self.place(batch, !card.idle), asked.elapsed())
            };
            let Some((placed, waited)) = past_card_waits(RESIDENCY_PERIOD, place) else {
                pengvin_probe::tally!("title memory residency: moves put off by a list that waits on the card", count);
                return;
            };
            if !card.idle {
                nvk::waited(waited.as_micros() as u64);
                pengvin_probe::tally!(
                    "title memory residency: microseconds a move waited for a busy card",
                    waited.as_micros() as u64
                );
            }
            if placed.moved {
                pace.moved(first.card);
            }
            if placed.full && first.card {
                pace.full(tick);
                return;
            }
            if placed.failed() && !placed.moved {
                pace.refused(tick, card);
                tell_busy(pace.refusals(), batch, waited, card);
                return;
            }
            if placed.failed() && !first.card {
                return;
            }
            if unhurried && policy.pacing && !card.idle && start.elapsed() >= RESIDENCY_PERIOD {
                return;
            }
        }
    }

    fn carry(&self, moves: &Moves, mirror: &mut Mirror, load: &mut Load, pace: &mut Pace) {
        use crate::console_side::{self, Shift};
        if self.door.ordered_moves() {
            if !self.carry_held(moves, mirror, load, pace) {
                self.carry_ordered(moves, pace);
            }
            return;
        }
        let start = std::time::Instant::now();
        let mut pending = moves.runs.as_slice();
        let total = pending.len();
        while let Some(first) = pending.first() {
            let next = (total - pending.len() + 1) as u32;
            let slot = start + RESIDENCY_PERIOD * next / total as u32;
            let left = slot.saturating_duration_since(std::time::Instant::now());
            if !moves.urgent && !left.is_zero() {
                console_side::quiet(left);
            }
            let force = moves.urgent || std::time::Instant::now() >= slot;
            let limit = if moves.urgent { total } else if force { 1 } else { 4 };
            let count = pending.iter().take(limit).take_while(|r| r.card == first.card).count();
            let (batch, rest) = pending.split_at(count);
            let mut placed = Outcome::default();
            let place = || {
                placed = self.place(batch, force);
                placed.moved
            };
            match console_side::shift(force, place, RESIDENCY_PERIOD) {
                Shift::Pending => return,
                Shift::Busy => continue,
                Shift::Moved | Shift::Unmoved => {}
            }
            if placed.failed() && !first.card {
                return;
            }
            pending = rest;
        }
    }

    fn place(&self, runs: &[Run], forced: bool) -> Outcome {
        let tick = TICK.load(Ordering::Relaxed);
        let mut state = self.state();
        let mut updates = Vec::with_capacity(runs.len());
        let mut selected = Vec::with_capacity(runs.len());
        let ordered = self.door.ordered_moves();
        for run in runs {
            let Some(Some(pool)) = state.pools.get_mut(run.id as usize) else {
                continue;
            };
            if pool.dead || pool.name != run.name || run.offset + run.len > pool.bytes {
                continue;
            }
            let index = (run.offset / GRAIN) as usize;
            let Some(page) = pool.pages.get_mut(index) else { continue };
            if page.card == run.card || page.gone || page.moving {
                continue;
            }
            page.moving = ordered;
            let action = PageAction::Move { pool: run.name.id(), card: run.card };
            updates.push(action.update(run.offset, run.len));
            selected.push((run, index));
        }
        let mut placed = Outcome::default();
        if updates.is_empty() {
            return placed;
        }
        if ordered {
            drop(state);
            self.door.move_pages(self.anchor, &mut updates);
            state = self.state();
        } else {
            self.door.move_pages(self.anchor, &mut updates);
        }
        for ((run, index), update) in selected.into_iter().zip(updates) {
            let Some(Some(pool)) = state.pools.get_mut(run.id as usize) else { continue };
            if pool.name != run.name {
                continue;
            }
            let page = &mut pool.pages[index];
            let made_again = std::mem::take(&mut page.moving) != ordered;
            if page.gone || made_again {
                continue;
            }
            if ordered && update.result != crate::vk::ffi::VK_SUCCESS {
                nvk::refused(run.len);
            }
            match update.result {
                crate::vk::ffi::VK_SUCCESS => {}
                crate::vk::ffi::VK_ERROR_OUT_OF_DEVICE_MEMORY => {
                    pengvin_probe::tally!("title memory residency: bytes with no room where they were to go", run.len);
                    placed.full = true;
                    continue;
                }
                _ => {
                    pengvin_probe::tally!("title memory residency: bytes the driver would not move", run.len);
                    placed.busy = true;
                    continue;
                }
            }
            match (run.card, run.kept) {
                (true, _) => pengvin_probe::tally!(
                    "title memory residency: bytes asked onto the card",
                    run.len
                ),
                (false, false) => pengvin_probe::tally!(
                    "title memory residency: bytes asked back to RAM",
                    run.len
                ),
                (false, true) => pengvin_probe::tally!(
                    "title memory residency: bytes asked back to RAM for CPU access",
                    run.len
                ),
            }
            if forced {
                pengvin_probe::tally!(
                    "title memory residency: bytes requested on forced passes",
                    run.len
                );
            }
            if ordered {
                nvk::moved(run.card, run.len, run.forecast);
            }
            page.forecast = run.forecast;
            page.card = run.card;
            if !run.card {
                page.activity.gpu = 0;
            }
            page.asked = tick;
            page.how = if forced { Asked::Forced } else { Asked::QueuesIdle };
            placed.moved = true;
        }
        drop(state);
        if placed.moved {
            crate::d3d12x::accounts::outdated();
        }
        placed
    }
}

/// Whether the last mapping applied at `at` showed the card memory there; `None` outside the title's addresses.
pub(crate) fn card_mapped(at: usize) -> Option<bool> {
    inside(at, 1).then(|| marked(&BOUND, at))
}

fn marked(map: &[AtomicU64], at: usize) -> bool {
    let page = at >> 16;
    map.get(page / 64).is_some_and(|w| w.load(Ordering::Relaxed) >> (page % 64) & 1 != 0)
}

pub fn tell_now(at: usize) -> String {
    let Some(um) = get() else {
        return "no unified memory".into();
    };
    match um.state.try_lock() {
        Ok(state) => told(at, &state),
        Err(std::sync::TryLockError::Poisoned(state)) => told(at, &state.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => format!("{}; its view and mapping changes not read: unified memory's state is held", marks(at)),
    }
}

fn marks(at: usize) -> String {
    let shown = pengvin_linux::mem::shown_any(at & !(K64 - 1), K64);
    format!("shown {shown} bound {} used {}", marked(&BOUND, at), marked(&USED, at))
}

fn told(at: usize, state: &State) -> String {
    let mut text = marks(at);
    match state.views.range(..=at).next_back().filter(|&(&start, &(len, ..))| at < start + len) {
        Some((&start, &(len, id, offset))) => {
            let within = offset + (at - start) as u64;
            text += &format!("; view {start:#x}+{len:#x} of pool {id} from {offset:#x}");
            if let Some(Some(pool)) = state.pools.get(id as usize) {
                let grain = pool.pages.get((within / GRAIN) as usize);
                text += &format!(
                    ", pool of {:#x} bytes vram {} paged {} dead {} wants card {} views {} name {:#x}, its page requested on card {:?} last used at tick {:?}, {} (now {})",
                    pool.bytes,
                    pool.vram,
                    pool.paged(),
                    pool.dead,
                    pool.want_card,
                    pool.views,
                    pool.name.id(),
                    grain.map(|p| p.card),
                    grain.map(|p| p.last),
                    match grain.map(|p| (p.asked, p.how)) {
                        Some((tick, how)) if how != Asked::Never => format!(
                            "card or RAM last requested at tick {tick}{} (the kernel moves it at the title's next submission, \
                             after all its work in flight, and may leave it in RAM)",
                            match how {
                                Asked::BeforeMapped => ", before the title mapped the pool",
                                Asked::QueuesIdle => ", with the title's queues idle",
                                _ => ", while the title's queues ran",
                            }
                        ),
                        Some(_) => "no card or RAM placement requested since it was made".to_owned(),
                        None => "no page there".to_owned(),
                    },
                    TICK.load(Ordering::Relaxed)
                );
            }
        }
        None => text += "; in no view",
    }
    let touched: Vec<String> = state
        .changed
        .iter()
        .filter(|&&(_, start, len)| at >= start && at < start + len)
        .map(|&(seq, start, len)| format!("{seq}: {start:#x}+{len:#x}"))
        .collect();
    text += &format!("; mapping changes there (of {} so far): {}", state.seq, touched.join(", "));
    text
}

fn origin_index(origin: Origin) -> usize {
    ORIGINS.iter().position(|&o| o == origin).unwrap_or(0)
}

const VA_STRIPES: u32 = 64;
const VA_STRIPE_SHIFT: u32 = 25; // 32 MiB per stripe, matching RADV_AMDGPU_UM_VA_STRIPE_SHIFT
/// The most VA stripes one `bind` call locks, so a wide flush does not hold all 64 stripes across concurrent maps.
const MAX_BIND_STRIPES: u32 = 4;
const MAX_WAITING: usize = 64;
const MAX_JOINED: usize = 512;
const MOST_LATER: usize = 256;

fn va_stripes_mask(at: usize, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    let first = start >> VA_STRIPE_SHIFT;
    let last = end.saturating_sub(1) >> VA_STRIPE_SHIFT;
    if last.saturating_sub(first) + 1 >= u64::from(VA_STRIPES) {
        return u64::MAX;
    }
    let lo = (first & u64::from(VA_STRIPES - 1)) as u32;
    let hi = (last & u64::from(VA_STRIPES - 1)) as u32;
    if lo <= hi {
        let n = hi - lo + 1;
        if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << lo }
    } else {
        let low_bits = if hi + 1 == 64 { u64::MAX } else { (1u64 << (hi + 1)) - 1 };
        let high_bits = u64::MAX << lo;
        low_bits | high_bits
    }
}

static WAITING: binds::Pending = binds::Pending::new();

/// The 64 KiB pages the last applied `bind` showed pages at; written only by [`bound`], under the lock the entries leave [`WAITING`] under.
static BOUND: [AtomicU64; PAGES / 64] = [const { AtomicU64::new(0) }; PAGES / 64];

fn bound(batch: &[binds::Bind]) {
    for b in batch {
        mark(&BOUND, b.at as usize, b.len as usize, b.source != binds::Source::Nothing);
    }
}

fn card_shows(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    WAITING.will_show(at as u64, end as u64, |a, b| {
        all_marked(&BOUND, a as usize, (b - a) as usize)
    })
}

fn shows(name: binds::Name, offset: u64, at: usize, len: usize, shadow: binds::Shadow) -> binds::Bind {
    binds::Bind { at: at as u64, len: len as u64, source: binds::Source::Pages { name, offset, shadow } }
}

fn shows_nothing(at: usize, len: usize) -> binds::Bind {
    binds::Bind { at: at as u64, len: len as u64, source: binds::Source::Nothing }
}

fn title_entries(state: &State, at: usize, len: usize) -> Vec<binds::Bind> {
    let end = at.saturating_add(len);
    let mut out = Vec::new();
    let mut cur = at;
    for (lo, hi, id, offset) in views_over(&state.views, at, end) {
        if lo > cur {
            out.push(shows_nothing(cur, lo - cur));
        }
        out.push(match state.pools.get(id as usize) {
            Some(Some(pool)) if !pool.plain() => shows(pool.name, offset, lo, hi - lo, binds::Shadow::Follows),
            _ => shows_nothing(lo, hi - lo),
        });
        cur = hi;
    }
    if cur < end {
        out.push(shows_nothing(cur, end - cur));
    }
    out
}

fn stripe_chunk_end(batch: &[binds::Bind], from: usize) -> usize {
    let mut mask = va_stripes_mask(batch[from].at as usize, batch[from].len as usize);
    let mut end = from + 1;
    while end < batch.len() {
        let next = mask | va_stripes_mask(batch[end].at as usize, batch[end].len as usize);
        if next.count_ones() > MAX_BIND_STRIPES {
            break;
        }
        mask = next;
        end += 1;
    }
    end
}

fn bind_batch(batch: &[binds::Bind], why: bind_stats::Why) -> Result<(), (usize, i32)> {
    let Some(um) = get() else {
        return Ok(());
    };
    let who = if pengvin_probe::ON { bind_stats::who() } else { 0 };
    let _binding = idle::doing(idle::What::Binds);
    let mut i = 0;
    while i < batch.len() {
        let j = if joins_binds() { batch.len() } else { stripe_chunk_end(batch, i) };
        let chunk = &batch[i..j];
        let started = pengvin_probe::ON.then(std::time::Instant::now);
        let done = um.bind(chunk);
        if let Some(started) = started {
            BINDS.add(why, who, chunk.len() as u64, started.elapsed().as_nanos() as u64);
        }
        done.map_err(|(k, result)| (i + k, result))?;
        i = j;
    }
    Ok(())
}

fn bind_failed(failed: binds::BindFailed) {
    static TIMES: AtomicU64 = AtomicU64::new(0);
    let times = TIMES.fetch_add(1, Ordering::Relaxed) + 1;
    let (at, len, result) = (failed.entry.at, failed.entry.len, failed.result);
    if failed.lost() {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            "unified memory: a bind failed and the driver could not take back what it had changed; the device is lost"
        );
    } else if times.is_power_of_two() {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            result,
            times,
            "unified memory: a bind changed nothing; its entries wait for the next queue point"
        );
    }
}

fn flush_waiting_in(
    waiting: &binds::Pending,
    over: Option<(usize, usize)>,
    which: impl Fn(binds::Order) -> bool,
    mut bind: impl FnMut(&[binds::Bind]) -> Result<(), (usize, i32)>,
    mut on_bound: impl FnMut(&[binds::Bind]),
) -> u64 {
    let over = over.map(|(at, len)| (at as u64, at.saturating_add(len.max(1)) as u64));
    match waiting.flush(over, &which, &mut bind, &mut on_bound) {
        Ok(_) => 0,
        Err(failed) => {
            let ranges = if (shared() || joins_binds()) && !failed.lost() { waiting.apart(over, K64 as u64, &which) } else { Vec::new() };
            if ranges.len() > 1 {
                return flush_apart(waiting, &ranges, which, bind, on_bound);
            }
            bind_failed(failed);
            failed.entry.len.div_ceil(K64 as u64).max(1)
        }
    }
}

/// Binds [`binds::Pending::apart`] ranges one by one: an import the card refuses holds back only its own, not what may
/// free the RAM for it. Returns the pages left waiting.
fn flush_apart(
    waiting: &binds::Pending,
    ranges: &[(u64, u64)],
    which: impl Fn(binds::Order) -> bool,
    mut bind: impl FnMut(&[binds::Bind]) -> Result<(), (usize, i32)>,
    mut on_bound: impl FnMut(&[binds::Bind]),
) -> u64 {
    let mut left = 0;
    for &(at, end) in ranges {
        if let Err(failed) = waiting.flush(Some((at, end)), &which, &mut bind, &mut on_bound) {
            let lost = failed.lost();
            left += (end - at).div_ceil(K64 as u64);
            bind_failed(failed);
            if lost {
                break;
            }
        }
    }
    left
}

fn flush_waiting(over: Option<(usize, usize)>, which: impl Fn(binds::Order) -> bool, why: bind_stats::Why) -> u64 {
    let bind = |batch: &[binds::Bind]| bind_batch(batch, why);
    flush_waiting_in(&WAITING, over, which, bind, bound)
}

static LISTS: AtomicU64 = AtomicU64::new(1);

fn stage_now(entries: impl IntoIterator<Item = binds::Bind>) -> binds::Order {
    stage_now_in(&WAITING, entries)
}

fn stage_private(entries: impl IntoIterator<Item = binds::Bind>) -> binds::Order {
    let order = binds::Order::Private(LISTS.fetch_add(1, Ordering::Relaxed));
    for entry in entries {
        WAITING.stage(entry, order, None);
    }
    order
}

fn stage_now_in(waiting: &binds::Pending, entries: impl IntoIterator<Item = binds::Bind>) -> binds::Order {
    let order = binds::Order::List(LISTS.fetch_add(1, Ordering::Relaxed));
    for entry in entries {
        waiting.stage(entry, order, None);
    }
    order
}

fn bind_staged_in(
    waiting: &binds::Pending,
    order: binds::Order,
    dead: Vec<Pool>,
    bind: impl FnMut(&[binds::Bind]) -> Result<(), (usize, i32)>,
    on_bound: impl FnMut(&[binds::Bind]),
) -> bool {
    // A queue point or a reach may have bound them first: then nothing of `order` waits, and that is success.
    let bound = flush_waiting_in(waiting, None, |o| o == order, bind, on_bound) == 0;
    if !bound {
        waiting.requeue(order, binds::Order::Next);
    }
    after_bind(waiting, bound, dead, free_pooled);
    bound
}

fn bind_staged(order: binds::Order, dead: Vec<Pool>, site: bind_stats::Site) -> bool {
    let bind = |batch: &[binds::Bind]| bind_batch(batch, bind_stats::Why::List(site));
    bind_staged_in(&WAITING, order, dead, bind, bound)
}

static VRAM_RECLAIMER: OnceLock<fn() -> bool> = OnceLock::new();

pub fn set_vram_reclaimer(f: fn() -> bool) {
    let _ = VRAM_RECLAIMER.set(f);
}

/// Synchronously reclaims deferred pool frees, idle streamed-texture VRAM,
/// empty card-only heap spares, and idle stream-pager VRAM slabs before a
/// live render-target resize.
pub fn reclaim_vram_for_resize() {
    if WAITING.busy() {
        flush_pending_reveals();
    }
    if let Some(um) = get()
        && let Some(kind) = um.vram
        && let Some(mt) = um.ctx.memory_properties.memoryTypes.get(kind as usize)
    {
        let _ = crate::console_side::trim_heap(mt.heapIndex, true);
    }
    let _ = crate::vk::memory::reclaim_card_spares();
    if let Some(reclaim) = VRAM_RECLAIMER.get() {
        let _ = reclaim();
    }
}

/// Entries a mapping thread staged to bind at once are bound here too: `card_shows` counts them as shown from staging,
/// so work submitted before their own `bind` must not run ahead of them.
pub fn flush_pending_reveals() -> u64 {
    flush_waiting(None, |o| o != binds::Order::Later, bind_stats::Why::Other)
}

pub fn flush_at_queue_point() -> u64 {
    if !WAITING.public_busy() {
        return 0;
    }
    flush_waiting(None, binds::Order::at_queue_point, bind_stats::Why::QueuePoint)
}

pub fn waits_later(at: usize, len: usize) -> bool {
    WAITING.waits_later(at as u64, at.saturating_add(len) as u64)
}

pub fn card_needs(at: usize, len: usize) {
    WAITING.needed(at as u64, at.saturating_add(len) as u64);
}

pub fn show_one_later() -> bool {
    let Some((at, end)) = WAITING.first_later() else {
        return false;
    };
    if flush_waiting(Some((at as usize, (end - at) as usize)), |o| o == binds::Order::Later, bind_stats::Why::Other) != 0 {
        WAITING.needed(at, end);
    }
    true
}

/// Binds the entries waiting over `[at, at + len)`, the lists of mapping threads included.
/// Returns the number of pages left waiting after a refused bind.
pub fn flush_pending_reveals_overlapping(at: usize, len: usize) -> u64 {
    flush_waiting(Some((at, len)), |_| true, bind_stats::Why::Other)
}

static BINDS: bind_stats::Tally = bind_stats::Tally::new();

pub fn log_binds(frames: u64, window_ms: u64) {
    if !pengvin_probe::ON {
        return;
    }
    tracing::info!("stats: binds {}", BINDS.take_line(frames, window_ms));
    if let Some(pages) = nvk::page_work() {
        tracing::info!(?pages, reused_bytes = ?nvk::reused_bytes(), stray_bytes = ?nvk::stray_bytes(), traffic = ?nvk::traffic(), "nvk: cumulative mapping and residency work");
    }
    if let Some(resting) = crate::vk::stalls::nvk_resting() {
        tracing::info!(?resting, "nvk: freed addresses that read zeros until they are used again");
    }
}

thread_local! {
    static DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn defer_in_order<T>(f: impl FnOnce() -> T) -> T {
    struct Put(bool);
    impl Drop for Put {
        fn drop(&mut self) {
            DEFERRED.with(|d| d.set(self.0));
        }
    }
    let put = Put(DEFERRED.with(|d| d.replace(true)));
    let out = f();
    drop(put);
    let most = if joins_binds() { MAX_JOINED } else { MAX_WAITING };
    if WAITING.public_len() > most {
        flush_waiting(None, |o| o == binds::Order::Next, bind_stats::Why::Other);
    }
    out
}

fn is_deferred() -> bool {
    DEFERRED.with(std::cell::Cell::get)
}

pub fn keep_until_shown(things: impl Send + 'static) {
    if is_deferred() {
        WAITING.keep(binds::Order::Next, Box::new(things));
    }
}

fn runs_of(at: usize, len: usize, want: bool) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (k, shown) in shown_pages(at, len).enumerate() {
        if shown != want {
            continue;
        }
        let page = at + k * K64;
        match runs.last_mut() {
            Some((start, n)) if *start + *n == page => *n += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

pub fn show_pages(id: u32, offset: u64, len: usize, at: usize) -> bool {
    if (at | len | offset as usize) & (K64 - 1) != 0 || len == 0 || !inside(at, len) {
        return false;
    }
    let gpu_only = crate::gpu_only::contains(at, len);
    assert!(
        gpu_only || !crate::gpu_only::touches(at, len),
        "page mapping crosses the GPU-only twin boundary at {at:#x}+{len:#x}"
    );
    let access = if gpu_only { Access::None } else { Access::ReadWrite };
    map(id, offset, len, at, access, true, is_deferred())
}

pub fn show_pages_later(id: u32, offset: u64, len: usize, at: usize) -> bool {
    if (at | len | offset as usize) & (K64 - 1) != 0 || len == 0 || !inside(at, len) || crate::gpu_only::touches(at, len) {
        return false;
    }
    map_with(id, offset, len, at, Access::ReadWrite, true, MapMode::Later)
}

/// [`show_pages`] for consecutive title addresses whose `pieces` `(pool, offset, bytes)` follow each other virtually.
/// Returns how many leading pieces were shown; the next was refused and nothing after it touched.
pub fn show_span(at: usize, pieces: &[(u32, u64, usize)]) -> usize {
    let one_by_one = || {
        let mut to = at;
        pieces
            .iter()
            .take_while(|&&(id, offset, len)| {
                let shown = show_pages(id, offset, len, to);
                to += len;
                shown
            })
            .count()
    };
    if pieces.len() <= 1 || get().is_none() {
        return one_by_one();
    }
    let len = pieces.iter().try_fold(0usize, |sum, &(_, _, len)| sum.checked_add(len));
    let Some(len) = len.filter(|&len| {
        at & (K64 - 1) == 0
            && inside(at, len)
            && pieces.iter().all(|&(_, offset, len)| len != 0 && (len | offset as usize) & (K64 - 1) == 0)
    }) else {
        return one_by_one();
    };
    let gpu_only = crate::gpu_only::contains(at, len);
    if !gpu_only && crate::gpu_only::touches(at, len) {
        return one_by_one();
    }
    let access = if gpu_only { Access::None } else { Access::ReadWrite };
    let defer = is_deferred();
    let mut shown = 0;
    let mut to = at;
    for &(id, offset, n) in pieces {
        if !map(id, offset, n, to, access, false, defer) {
            break;
        }
        shown += 1;
        to += n;
    }
    if to > at {
        notify_mapped(at as u64, (to - at) as u64);
    }
    shown
}

pub fn hide_pages(at: usize, len: usize, by: crate::console_side::Hider) -> bool {
    if (at | len) & (K64 - 1) != 0 || len == 0 || !inside(at, len) {
        return false;
    }
    crate::console_side::release_range(at as u64, len as u64, crate::console_side::Freed::Pages(by));
    if !has_shown_pages(at, len) {
        return true;
    }
    let deferred = is_deferred();
    // Before `unmap` takes the state lock: the texture spans have their own.
    let keep = by == crate::console_side::Hider::Copy && !crate::console_side::texture_in(at as u64, len as u64);
    let was = CARD_KEEPS.with(|c| c.replace(keep));
    let done = unmap(at, len, deferred, true);
    CARD_KEEPS.with(|c| c.set(was));
    done
}

thread_local! {
    /// A page-mapping copy's hide of buffer pages: the card keeps its entry (`unmap`).
    static CARD_KEEPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The ranges whose hide `unmap` left on the card, by address: their length and the pool the card still
/// reads there. Each holds one count of that pool's `views`, so no pool is freed while the card shows it.
/// Taken under the state lock where both are held; the lock order is the state, then this, then `WAITING`.
static CARD_KEPT_AT: Mutex<BTreeMap<usize, (usize, u32)>> = Mutex::new(BTreeMap::new());

fn card_kept_at() -> MutexGuard<'static, BTreeMap<usize, (usize, u32)>> {
    lock(&CARD_KEPT_AT)
}

/// Hides left on the card and their bytes, then the kept bytes later hidden because their pool went, a
/// texture was placed over them, or their reservation was released.
static CARD_KEPT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[derive(Clone, Copy)]
enum KeptHidden {
    PoolGone = 2,
    Texture = 3,
    Released = 4,
}

fn card_kept(state: &mut State, pieces: &[(usize, usize, u32)]) {
    let mut kept = card_kept_at();
    for &(at, len, id) in pieces {
        // The card still reads the old page there; what the title holds and `reach` check no longer count it as shown.
        mark(&BOUND, at, len, false);
        state.pins(id, 1, 0);
        kept.insert(at, (len, id));
    }
    drop(kept);
    if !cfg!(feature = "diagnostics") {
        return;
    }
    let len: usize = pieces.iter().map(|p| p.1).sum();
    let n = CARD_KEPT[0].fetch_add(1, Ordering::Relaxed) + 1;
    let pages = (CARD_KEPT[1].fetch_add(len as u64, Ordering::Relaxed) + len as u64) >> 16;
    if n.is_power_of_two() {
        let [_, _, pool_gone, texture, released] = std::array::from_fn(|i| CARD_KEPT[i].load(Ordering::Relaxed) >> 16);
        tracing::info!(
            hides = n,
            pages,
            hidden_pool_gone = pool_gone,
            hidden_texture = texture,
            hidden_released = released,
            "page-mapping copies' hides of buffer pages left in the card's page table, and the pages hidden later (#1985)"
        );
    }
}

fn kept_hidden(why: KeptHidden, len: usize) {
    if cfg!(feature = "diagnostics") {
        CARD_KEPT[why as usize].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// Cuts the kept ranges' parts over `at..at + len` out of the record and gives the pools back the counts
/// they held: a range cut in two keeps one count per side. Under the state lock. A pool left with no view is
/// already dead (`pool_gone` takes a dying pool's kept ranges first), so it is returned for the caller to
/// free once the card no longer shows it.
fn unkeep_card(state: &mut State, at: usize, len: usize) -> (Vec<(usize, usize)>, Vec<Pool>) {
    let mut kept = card_kept_at();
    let mut cuts = Vec::new();
    let mut dead = Vec::new();
    for piece in cut(&mut kept, at, at.saturating_add(len)) {
        cuts.push((piece.from, piece.to - piece.from));
        dead.extend(state.pins(piece.was.1, piece.left, 1));
    }
    (cuts, dead)
}

/// Stages a hide of the kept ranges over `at..at + len` for the next queue point, which binds before any work
/// that could read them is submitted; a later show at the same address stages after it and wins. The ranges
/// stay recorded, and keep their pools, until they are shown again or their pool goes.
pub fn hide_card_kept(at: usize, len: usize) {
    let kept = card_kept_at();
    if kept.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let mut hidden = 0;
    for (base, (bytes, _)) in overlapping(&kept, at, end) {
        let (from, to) = (base.max(at), (base + bytes).min(end));
        WAITING.stage(shows_nothing(from, to - from), binds::Order::Next, None);
        hidden += to - from;
    }
    drop(kept);
    kept_hidden(KeptHidden::Texture, hidden);
}

pub fn span(at: usize, len: usize) {
    let Some(um) = get() else {
        return;
    };
    um.state().spans.insert(at, len);
    tracing::debug!(
        at = format_args!("{at:#x}"),
        kb = len >> 10,
        "unified memory: a stretch of title addresses"
    );
}

pub fn span_gone(at: usize) -> Option<usize> {
    let um = get()?;
    let mut state = um.state();
    let len = state.spans.remove(&at)?;
    // The addresses may go to other memory now: the card stops reading the old pool's pages there first.
    let (cut, dead) = unkeep_card(&mut state, at, len);
    for &(at, len) in &cut {
        WAITING.stage(shows_nothing(at, len), binds::Order::Next, None);
        kept_hidden(KeptHidden::Released, len);
    }
    if !dead.is_empty() {
        WAITING.keep(binds::Order::Next, Box::new(DeferredPoolFree(dead)));
    }
    drop(state);
    crate::console_side::release_range(at as u64, len as u64, crate::console_side::Freed::Span);
    Some(len)
}

static UNSHOWN_REACHES: AtomicU64 = AtomicU64::new(0);
static OUTSIDE_REACHES: AtomicU64 = AtomicU64::new(0);
static CARD_BEHIND_REACHES: AtomicU64 = AtomicU64::new(0);

pub fn outside_reaches() -> u64 {
    OUTSIDE_REACHES.load(Ordering::Relaxed)
}

pub fn outside_window(at: u64, len: u64) -> bool {
    !inside(at as usize, len.max(1) as usize)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtualAllocShape {
    CommittedPage,
    CommitUnderPage,
    ReserveOnly,
    OtherProtection,
    NamedAddress,
    OtherKind,
    WindowRefused,
}

const SHAPES: [&str; 7] = [
    "a commit at or over a page, read-write",
    "a commit under a page",
    "reserve-only",
    "another protection",
    "an address the title named",
    "another allocation type",
    "the window refused",
];

struct ShapeCounts {
    calls: AtomicU64,
    asked: [AtomicU64; 2],
    live: [AtomicU64; 2],
}

static SHAPE_COUNTS: [ShapeCounts; SHAPES.len()] = [const {
    ShapeCounts { calls: AtomicU64::new(0), asked: [const { AtomicU64::new(0) }; 2], live: [const { AtomicU64::new(0) }; 2] }
}; SHAPES.len()];

fn count(blocks: &[AtomicU64; 2], len: usize, more: bool) {
    if more {
        blocks[0].fetch_add(1, Ordering::Relaxed);
        blocks[1].fetch_add(len as u64, Ordering::Relaxed);
    } else {
        blocks[0].fetch_sub(1, Ordering::Relaxed);
        blocks[1].fetch_sub(len as u64, Ordering::Relaxed);
    }
}

pub fn virtual_alloc_called(shape: VirtualAllocShape) {
    if pengvin_probe::ON {
        SHAPE_COUNTS[shape as usize].calls.fetch_add(1, Ordering::Relaxed);
    }
}

static OUTSIDE_BLOCKS: Mutex<BTreeMap<usize, (usize, &'static str, VirtualAllocShape)>> =
    Mutex::new(BTreeMap::new());

pub fn outside_block(at: usize, len: usize, origin: &'static str, shape: VirtualAllocShape) {
    if at == 0 || inside(at, len) {
        return;
    }
    let mut blocks = lock(&OUTSIDE_BLOCKS);
    match blocks.insert(at, (len, origin, shape)) {
        Some((old_len, _, old_shape)) => count(&SHAPE_COUNTS[old_shape as usize].live, old_len, false),
        None => count(&SHAPE_COUNTS[shape as usize].asked, len, true),
    }
    count(&SHAPE_COUNTS[shape as usize].live, len, true);
}

pub fn outside_block_gone(at: usize) {
    if let Some((len, _, shape)) = lock(&OUTSIDE_BLOCKS).remove(&at) {
        count(&SHAPE_COUNTS[shape as usize].live, len, false);
    }
}

pub fn virtual_alloc_report() -> String {
    let load = |n: &AtomicU64| n.load(Ordering::Relaxed);
    let calls: u64 = SHAPE_COUNTS.iter().map(|counts| load(&counts.calls)).sum();
    let by_shape = SHAPES
        .iter()
        .zip(&SHAPE_COUNTS)
        .filter_map(|(label, counts)| {
            let n = load(&counts.calls);
            (n > 0).then(|| format!("{label}: {n}"))
        })
        .collect::<Vec<_>>()
        .join(", ");
    let head = if !pengvin_probe::ON {
        "VirtualAlloc".to_string()
    } else if calls == 0 {
        "VirtualAlloc: no call".to_string()
    } else if calls == 1 {
        format!("VirtualAlloc: 1 call ({by_shape})")
    } else {
        format!("VirtualAlloc: {calls} calls ({by_shape})")
    };
    let parts: Vec<String> = SHAPES
        .iter()
        .zip(&SHAPE_COUNTS)
        .filter_map(|(label, counts)| {
            let asked = load(&counts.asked[0]);
            (asked != 0).then(|| {
                format!(
                    "{label}: {asked} block{}, {} asked, {} now",
                    if asked == 1 { "" } else { "s" },
                    bytes_of(load(&counts.asked[1])),
                    live(load(&counts.live[0]), load(&counts.live[1])),
                )
            })
        })
        .collect();
    let outside = if parts.is_empty() {
        "blocks outside the title's window: none".to_string()
    } else {
        format!("blocks outside the title's window: {}", parts.join("; "))
    };
    format!("{head}; {outside}")
}

static REPORTED: Mutex<Option<String>> = Mutex::new(None);

pub fn virtual_alloc_changed() -> Option<String> {
    let report = virtual_alloc_report();
    let mut last = lock(&REPORTED);
    if last.as_deref() == Some(report.as_str()) {
        return None;
    }
    *last = Some(report.clone());
    Some(report)
}

fn live(blocks: u64, bytes: u64) -> String {
    format!("{blocks} block{} {}", if blocks == 1 { "" } else { "s" }, bytes_of(bytes))
}

fn bytes_of(n: u64) -> String {
    if n >= 1 << 20 {
        format!("{:.1} MiB", n as f64 / (1u64 << 20) as f64)
    } else if n >= 1 << 10 {
        format!("{:.1} KiB", n as f64 / (1u64 << 10) as f64)
    } else {
        format!("{n} B")
    }
}

fn outside_origin(at: usize) -> &'static str {
    lock(&OUTSIDE_BLOCKS)
        .range(..=at)
        .next_back()
        .filter(|&(&base, &(len, _, _))| at < base.saturating_add(len))
        .map_or("not a host allocation the title made through us", |(_, &(_, origin, _))| origin)
}

pub fn unshown_reaches() -> u64 {
    UNSHOWN_REACHES.load(Ordering::Relaxed)
}

pub fn reach(what: &'static str, at: u64, len: u64) -> bool {
    if at == 0 {
        return true;
    }
    let at_usize = at as usize;
    let len_usize = len.max(1) as usize;
    // A retile reads its source now: bind what waits over it first.
    if what == "a retile's source" {
        flush_pending_reveals_overlapping(at_usize, len_usize);
    }
    if crate::cpu_only::REGISTRY.touches(at_usize, len as usize) {
        crate::cpu_only::reached(what, at, len);
    }
    let inside = inside(at_usize, len_usize);
    if get().is_none() || (inside && card_shows(at_usize, len_usize)) {
        return true;
    }
    // Cold path: sample title state before re-checking card_shows so a concurrent map that
    // staged its card entry before publishing the shown bit is never misreported as card-behind.
    let title = inside && holds(at_usize, len_usize);
    if inside && card_shows(at_usize, len_usize) {
        return true;
    }
    given(what, at, len);
    let times = UNSHOWN_REACHES.fetch_add(1, Ordering::Relaxed) + 1;
    if !inside {
        let outside = OUTSIDE_REACHES.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::error!(
            what,
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            window_end = format_args!("{:#x}", SPACE.1),
            from = outside_origin(at as usize),
            frame = crate::frame::current(),
            outside,
            "the card is given an address range past the title's window: nothing can be mapped for the card there"
        );
    } else if title {
        // Title memory shows every page and the card does not, and no entry waits that would show it.
        let behind = CARD_BEHIND_REACHES.fetch_add(1, Ordering::Relaxed) + 1;
        if behind <= 32 || behind.is_power_of_two() {
            tracing::error!(
                what,
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                frame = crate::frame::current(),
                behind,
                "the card is given an address range title memory shows but the card does not"
            );
        }
    } else if times.is_power_of_two() {
        // Title memory does not map it either: the card reads zero there until the title maps it and the range is retiled again.
        tracing::info!(
            what,
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            frame = crate::frame::current(),
            times,
            "the card is given an address range title memory does not map (all of); it reads zero there"
        );
    }
    false
}

pub fn holds(at: usize, len: usize) -> bool {
    inside(at, len) && shown_pages(at, len).all(|shown| shown)
}

pub fn has_shown_pages(at: usize, len: usize) -> bool {
    let span = pages(at, len.max(1));
    !span.is_empty() && pengvin_linux::mem::shown_any(span.start * K64, span.len() * K64)
}

pub fn shown_page_counts(at: usize, len: usize) -> (usize, usize) {
    let first = at >> 16;
    let last = at.saturating_add(len.max(1)).saturating_add(K64 - 1) >> 16;
    let total = last.saturating_sub(first);
    let shown = (first.min(PAGES)..last.min(PAGES))
        .filter(|&page| pengvin_linux::mem::shown_any(page << 16, K64))
        .count();
    (shown, total)
}

pub fn refuse() {
    if get().is_some() && !REFUSED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            "unified memory: title memory the driver could not back; what is asked for from here on is shown to the card as zeros"
        );
    }
}
