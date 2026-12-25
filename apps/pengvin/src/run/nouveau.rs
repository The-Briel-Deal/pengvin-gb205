//! What stands between an NVIDIA card and NVK sharing the title's memory with it.

use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use pengvin_core::config::en;
use pengvin_gpu::vk::cuda::{Architecture, chip_of_device};

use super::driver::{Gpu, NVIDIA};
use crate::setup::firmware::{self, Firmware};
use crate::setup::nouveau::{
    GB205_PROFILE, Module as Built, NEWER_FIRMWARE_PROFILE, TRUSTED, gb205_version, newer_firmware_version, running, version,
};
use crate::setup::tool;

/// The kernel side of an NVIDIA card, as NVK sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Module {
    /// The patched Nouveau module drives the card.
    Patched,
    /// A Nouveau module patched by another PengVIn version drives the card.
    Older,
    /// The standard Nouveau module drives the card.
    Standard,
    /// Another kernel driver drives the card, named as the kernel names it.
    Other(String),
    /// No kernel driver drives the card.
    Unbound,
    /// Nouveau drives the card, but its render node did not answer.
    Unreadable,
}

impl Module {
    /// The Nouveau module in a report, a log or a record.
    pub fn name(&self) -> Option<&'static str> {
        match self {
            Self::Patched => Some("current"),
            Self::Older => Some("older"),
            Self::Standard => Some("standard"),
            _ => None,
        }
    }

    /// One sentence on what this means for running the title on NVK.
    pub fn advice(&self) -> String {
        match self {
            Self::Patched => "NVK can share the title's memory with this card.".to_owned(),
            Self::Older => "NVK can share the title's memory with this card, but its Nouveau module is from another PengVIn version.".to_owned(),
            Self::Standard => "NVK needs the patched Nouveau module to share the title's memory.".to_owned(),
            Self::Other(name) if name == "nvidia" => "The card runs NVIDIA's own driver: NVK needs the Nouveau module.".to_owned(),
            Self::Other(name) => format!("The card runs the {name} kernel driver: NVK needs the Nouveau module."),
            Self::Unbound => "No kernel driver runs the card: NVK needs the Nouveau module.".to_owned(),
            Self::Unreadable => "The card runs Nouveau, but PengVIn could not ask which module it is.".to_owned(),
        }
    }
}

/// The kernel side of an NVIDIA card.
pub fn of(gpu: &Gpu) -> Module {
    module(&gpu.sysfs, Path::new("/dev/dri"))
}

/// Whether the Nouveau module in the kernel is made of this build's patches, whoever built it.
pub fn current() -> bool {
    let loaded = std::fs::read_to_string("/sys/module/nouveau/version").unwrap_or_default();
    let loaded = loaded.trim();
    // A profile of `build-nouveau.sh` follows the version after a dash. Those for the newer firmware have to match too.
    let (patches, profile) = loaded.split_once('-').unwrap_or((loaded, ""));
    if profile.starts_with(NEWER_FIRMWARE_PROFILE) {
        loaded == newer_firmware_version()
    } else if profile.starts_with(GB205_PROFILE) {
        loaded == gb205_version()
    } else {
        patches == version()
    }
}

fn module(sysfs: &Path, dev: &Path) -> Module {
    let Ok(link) = sysfs.join("driver").read_link() else {
        return Module::Unbound;
    };
    let name = link.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
    if name != "nouveau" {
        return Module::Other(name);
    }
    if current() {
        return Module::Patched;
    }
    let Some(file) = render_node(sysfs, dev) else {
        return Module::Unreadable;
    };
    match pengvin_linux::drm::nouveau_place_version(file.as_raw_fd()) {
        Ok(_) => Module::Older,
        Err(libc::EINVAL) => Module::Standard,
        Err(_) => Module::Unreadable,
    }
}

fn render_node(sysfs: &Path, dev: &Path) -> Option<File> {
    let mut entries = std::fs::read_dir(sysfs.join("drm")).ok()?.flatten().map(|entry| entry.file_name());
    let node = entries.find(|name| name.to_string_lossy().starts_with("renderD"))?;
    OpenOptions::new().read(true).write(true).open(dev.join(node)).ok()
}

pub fn lost_work(gpu: &Gpu) -> bool {
    gpu.vendor == NVIDIA
        && render_node(&gpu.sysfs, Path::new("/dev/dri"))
            .and_then(|card| pengvin_linux::drm::nouveau_lost_channels(card.as_raw_fd()))
            .is_some_and(|channels| channels > 0)
}

/// The kernel driver a card runs, or should run, as the switch names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Driver {
    Nvidia,
    /// The Nouveau module of the running kernel.
    Nouveau,
    /// A Nouveau module from a file, such as the patched one.
    File,
    Unbound,
}

impl Driver {
    fn name(self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia",
            Self::Nouveau => "nouveau",
            Self::File => "file",
            Self::Unbound => "none",
        }
    }

    fn rollback(self) -> Self {
        match self {
            Self::File => Self::Nouveau,
            driver => driver,
        }
    }

    /// The driver a card is on, if the switch may move it: a card that another driver holds, such as `vfio-pci`, or
    /// an unbound card reserved with `driver_override` in sysfs, is left alone.
    fn of(module: &Module) -> Option<Self> {
        match module {
            Module::Patched | Module::Older => Some(Self::File),
            Module::Standard | Module::Unreadable => Some(Self::Nouveau),
            Module::Other(name) if name == "nvidia" => Some(Self::Nvidia),
            Module::Other(_) => None,
            Module::Unbound => Some(Self::Unbound),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum Choice {
    /// Put the NVIDIA cards on Nouveau, which NVK runs on.
    Nouveau,
    /// Put the NVIDIA cards back on NVIDIA's own driver.
    Nvidia,
    /// Keep the switch to Nouveau just made. Without this, or a login, it goes back after three minutes.
    Keep,
}

#[derive(clap::Args)]
pub struct Args {
    #[arg(value_enum)]
    to: Choice,
    /// Load this Nouveau module instead of the standard one, such as the patched one that
    /// patches/nvidia/build-nouveau.sh builds.
    #[arg(long, value_name = "FILE")]
    module: Option<PathBuf>,
    #[arg(long, conflicts_with = "module", help = "Load PengVIn's own Nouveau module, which NVK needs. Run `pengvin setup nouveau` first")]
    patched: bool,
    #[command(flatten)]
    layers: super::Layers,
    /// Show the steps, and change nothing.
    #[arg(long)]
    dry_run: bool,
}

/// Why the cards cannot be switched.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Refusal {
    NoCard,
    Already(Driver),
    NoDesktopNvk,
    NoFirmware(MissingFirmware),
    Missing(Vec<&'static str>),
    OtherKernel { file: String, kernel: String },
    Unsigned,
    FromFile,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoCard => f.write_str("There is no NVIDIA card to switch."),
            Self::Already(Driver::Nvidia) => f.write_str("Every NVIDIA card already runs NVIDIA's driver."),
            Self::Already(_) => f.write_str("Every NVIDIA card already runs Nouveau."),
            Self::NoDesktopNvk => f.write_str(en(
                "The desktop needs your distribution’s NVK driver first: install vulkan-nouveau, or mesa-vulkan-drivers.",
            )),
            Self::NoFirmware(MissingFirmware { folder, empty: true, .. }) => write!(
                f,
                "The card’s firmware folder {folder} is empty: remove it, then reinstall linux-firmware-nvidia, or nvidia-gpu-firmware."
            ),
            Self::NoFirmware(MissingFirmware { folder, .. }) => write!(
                f,
                "The card’s firmware is missing from {folder}: install linux-firmware-nvidia, or nvidia-gpu-firmware."
            ),
            Self::Unsigned => f.write_str(en(
                "Secure Boot needs a key enrolled on this PC to sign PengVIn’s module. Without one, turn it off in the BIOS.",
            )),
            Self::FromFile => f.write_str(en("With Secure Boot on, switch the driver in the launcher.")),
            Self::Missing(modules) => write!(
                f,
                "The running kernel has no {} module, as after a kernel update: restart the computer first.",
                modules.join(", ")
            ),
            Self::OtherKernel { file, kernel } => {
                write!(f, "The module was built for kernel {file}, and this one is {kernel}: build it again.")
            }
        }
    }
}

/// What a switch needs from the machine, read before anyone is logged out.
struct Machine {
    desktop_nvk: bool,
    firmware: Vec<MissingFirmware>,
    /// Kernel modules of the running kernel that are not installed.
    missing: Vec<&'static str>,
    /// The kernel the `--module` file was built for, and the running one.
    kernels: Option<(String, String)>,
    /// The kernel only loads signed modules.
    signed_only: bool,
    signing_key: bool,
    from_file: bool,
}

const LOADED: &str = "/run/pengvin-driver-nouveau.ko";
const ACTIVE: &str = "/run/pengvin-driver-active.ko";
const LABEL: &str = "{ chcon -t modules_object_t /run/pengvin-driver-nouveau.ko 2>/dev/null || true; }";
const BUILDING: &str = "building";
const UNBUILT: &str = en("The kernel module did not build. The log is /var/lib/pengvin/nouveau/build.log.");
const SIGNING_KEYS: [(&str, &str); 3] = [
    ("/var/lib/dkms/mok.key", "/var/lib/dkms/mok.pub"),
    ("/var/lib/shim-signed/mok/MOK.priv", "/var/lib/shim-signed/mok/MOK.der"),
    ("/etc/pki/akmods/private/private_key.priv", "/etc/pki/akmods/certs/public_key.der"),
];

fn has_signing_key(host: &Path) -> bool {
    SIGNING_KEYS.iter().any(|(_, certificate)| {
        host.join(certificate.trim_start_matches('/')).try_exists().unwrap_or(true)
    })
}

fn pick_key() -> String {
    let keys = SIGNING_KEYS.map(|(key, certificate)| format!("{key}:{certificate}")).join(" ");
    let unsigned = quoted(&Refusal::Unsigned.to_string());
    format!(
        r#"hash=$(sed -n 's/^CONFIG_MODULE_SIG_HASH="\(.*\)"$/\1/p' "$build/.config" 2>/dev/null)
sign() {{ "$build/scripts/sign-file" "${{hash:-sha256}}" "${{1%:*}}" "${{1#*:}}" {LOADED} 2>/dev/null; }}
trusted() {{
    head -c 64 /dev/zero > {LOADED} && sign "$1" && {LABEL} || return 1
    LC_ALL=C insmod {LOADED} 2>&1 | grep -q 'Invalid module format'
}}
key=
for pair in {keys}; do
    if trusted "$pair"; then key=$pair; break; fi
done
[ -n "$key" ] || refuse {unsigned}
place() {{ cp "$module" {LOADED} && sign "$key"; }}
"#
    )
}

fn build(built: &Built, signed: bool) -> String {
    let module = quoted(&built.trusted());
    let profile = quoted(built.profile());
    let place = if signed { pick_key() } else { format!("place() {{ cp \"$module\" {LOADED}; }}\n") };
    let unbuilt = quoted(UNBUILT);
    let root_path = tool::ROOT_PATH;
    format!(
        r#"set -u
umask 022
export PATH={root_path}
module={module}
build=/lib/modules/$(uname -r)/build
refuse() {{ rm -rf {LOADED} ${{work:+"$work"}}; echo "$1" >&2; exit 1; }}
{place}if [ ! -f "$module" ]; then
    echo {BUILDING}
    mkdir -p {TRUSTED} && work=$(mktemp -d) || refuse {unbuilt}
    {{
        tar -xf - --no-same-owner -C "$work" &&
            bash "$work/patches/build-nouveau.sh" "$work/linux" "$work/nouveau.ko" "$build" "$(nproc)" {profile} </dev/null &&
            cp "$work/nouveau.ko" "$module.new" && mv "$module.new" "$module"
    }} > {TRUSTED}/build.log 2>&1 || refuse {unbuilt}
    active=$(cat /sys/module/nouveau/version 2>/dev/null || :)
    for old in {TRUSTED}/*.ko; do
        [ "$old" = "$module" ] || [ "$old" = "{TRUSTED}/$(uname -r)-$active.ko" ] || rm -f "$old"
    done
    rm -rf "$work"
fi
place || refuse {unbuilt}
exec "$@"
"#
    )
}

pub fn signed_only() -> bool {
    let read = |path: &str| std::fs::read_to_string(path).unwrap_or_default();
    let locked = read("/sys/kernel/security/lockdown");
    read("/sys/module/module/parameters/sig_enforce").trim() == "Y" || !locked.is_empty() && !locked.contains("[none]")
}

/// Unloading a driver takes it from every card it runs, so all the NVIDIA cards it may move switch together.
fn refusal(cards: &[Driver], to: Driver, machine: &Machine) -> Option<Refusal> {
    let already = |card: &Driver| match to {
        Driver::Nouveau => matches!(card, Driver::Nouveau | Driver::File),
        // A file may be a newer build of the module the cards run, so it is always loaded again.
        Driver::File => false,
        _ => *card == to,
    };
    // The switch goes back to the driver each card had, so those have to be there too.
    let mut needed: Vec<&'static str> = Vec::new();
    for driver in cards.iter().copied().map(Driver::rollback).chain([to]) {
        let modules: &[&str] = match driver {
            Driver::Nvidia => &["nvidia_drm", "nvidia_uvm"],
            Driver::Nouveau => &["nouveau"],
            Driver::File | Driver::Unbound => &[],
        };
        needed.extend(modules.iter().filter(|module| machine.missing.contains(module)));
    }
    needed.sort_unstable();
    needed.dedup();
    if cards.is_empty() {
        Some(Refusal::NoCard)
    } else if cards.iter().all(already) {
        Some(Refusal::Already(to))
    } else if !needed.is_empty() {
        Some(Refusal::Missing(needed))
    } else if let Some((file, kernel)) = machine.kernels.as_ref().filter(|(file, kernel)| file != kernel) {
        Some(Refusal::OtherKernel { file: file.clone(), kernel: kernel.clone() })
    } else if to == Driver::File && machine.signed_only && machine.from_file {
        Some(Refusal::FromFile)
    } else if to == Driver::File && machine.signed_only && !machine.signing_key {
        Some(Refusal::Unsigned)
    } else if to != Driver::Nvidia && !machine.desktop_nvk {
        // On recent cards Mesa's OpenGL for Nouveau runs on NVK, so without it the desktop starts with a dark screen.
        Some(Refusal::NoDesktopNvk)
    } else {
        let missing = machine.firmware.iter().find(|missing| missing.needed() && to != Driver::Nvidia)?;
        Some(Refusal::NoFirmware(missing.clone()))
    }
}

fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

/// Where the Vulkan loader finds the system's drivers, which the desktop uses.
const SYSTEM_ICD_DIRS: [&str; 3] = ["/etc/vulkan/icd.d", "/usr/local/share/vulkan/icd.d", "/usr/share/vulkan/icd.d"];

/// Whether the system has NVK for the desktop, not only PengVIn's own build.
fn desktop_nvk(host: &Path) -> bool {
    let dirs = SYSTEM_ICD_DIRS.map(|dir| host.join(dir.trim_start_matches('/')));
    dirs.iter().filter_map(|dir| std::fs::read_dir(dir).ok()).flatten().flatten().any(|entry| {
        std::fs::read_to_string(entry.path()).is_ok_and(|manifest| manifest.contains("libvulkan_nouveau"))
    })
}

/// The GSP firmware of a card, which the system lacks.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MissingFirmware {
    /// Where the firmware should be.
    folder: String,
    /// The folder is there with nothing in it. Some packages leave one where the link to another chip's folder should be.
    empty: bool,
    card: Architecture,
}

impl MissingFirmware {
    /// Nouveau cannot start an RTX 40 or 50 card without the firmware. An older card starts, but its clocks stay low.
    fn needed(&self) -> bool {
        matches!(self.card, Architecture::Ada | Architecture::Blackwell)
    }

    fn of(host: &Path, kernel: &str, device: u32) -> Option<Self> {
        let booter = &["gsp", "bootloader", "booter_load", "booter_unload"][..];
        let both = &["570.144", "535.113.01"][..];
        let card = Architecture::of_device(device)?;
        let (family, files, versions) = match card {
            Architecture::Turing => (["tu102", "tu104", "tu106", "tu116", "tu117"], booter, both),
            Architecture::Ampere => (["ga102", "ga103", "ga104", "ga106", "ga107"], booter, both),
            Architecture::Ada => (["ad102", "ad103", "ad104", "ad106", "ad107"], booter, both),
            Architecture::Blackwell => {
                (["gb202", "gb203", "gb205", "gb206", "gb207"], &["gsp", "bootloader", "fmc"][..], &["570.144"][..])
            }
        };
        // The kernel looks in these folders in this order, for the file itself or compressed.
        let folders = [format!("updates/{kernel}"), "updates".to_owned(), kernel.to_owned(), String::new()];
        let found = |file: &str| {
            folders.iter().any(|folder| {
                let folder = host.join("lib/firmware").join(folder);
                ["", ".zst", ".xz"].iter().any(|packed| folder.join(format!("{file}{packed}")).exists())
            })
        };
        let has = |chip: &str| {
            versions.iter().any(|version| files.iter().all(|file| found(&format!("nvidia/{chip}/gsp/{file}-{version}.bin"))))
        };
        // Nouveau only opens the folder of the card's own chip. For a chip not known here, any of the family will do.
        let chip = chip_of_device(device);
        if chip.map_or_else(|| family.iter().any(|chip| has(chip)), has) {
            return None;
        }
        let folder = chip.map_or_else(|| "lib/firmware/nvidia".to_owned(), |chip| format!("lib/firmware/nvidia/{chip}"));
        Some(Self {
            empty: chip.is_some() && std::fs::read_dir(host.join(&folder)).is_ok_and(|mut files| files.next().is_none()),
            folder: format!("/{folder}"),
            card,
        })
    }

    fn all(cards: &[(&Gpu, Driver)], kernel: &str) -> Vec<Self> {
        // A system with a firmware folder of its own keeps its files where only its kernel has to find them.
        if std::fs::read_to_string(FIRMWARE_PATH).is_ok_and(|path| !path.trim().is_empty()) {
            return Vec::new();
        }
        cards.iter().filter_map(|(gpu, _)| Self::of(&tool::host(), kernel, gpu.device_id()?)).collect()
    }
}

/// The firmware folder that a card misses and runs much slower on Nouveau without.
pub fn slower_without(gpus: &[Gpu]) -> Option<String> {
    let missing = MissingFirmware::all(&movable(gpus), &running());
    missing.into_iter().find(|missing| !missing.needed()).map(|missing| missing.folder)
}

/// The kernel a module was built for, from its vermagic.
pub fn built_for(module: &str) -> Option<String> {
    let out = tool::on_host("modinfo").args(["-F", "vermagic", module]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    text.split_whitespace().next().filter(|_| out.status.success()).map(str::to_owned)
}

/// The target module of a `modprobe.d` `install` command such as Debian's
/// `modprobe nvidia-modeset ; modprobe -i nvidia-current-drm $CMDLINE_OPTS`.
fn install_target(command: &str) -> Option<&str> {
    let mut target = None;
    for part in command.split([';', '&', '|']) {
        let mut words = part.split_whitespace();
        let Some(program) = words.next() else {
            continue;
        };
        if program != "modprobe" && !program.ends_with("/modprobe") {
            continue;
        }
        let mut ignore_install = false;
        for word in words {
            if word == "--ignore-install"
                || (word.starts_with('-')
                    && !word.starts_with("--")
                    && word.as_bytes().contains(&b'i'))
            {
                ignore_install = true;
            } else if word.starts_with('-') || word.starts_with('$') {
                continue;
            } else if ignore_install {
                let name = word.trim_matches(['"', '\'']);
                if !name.is_empty() {
                    target = Some(name);
                    break;
                }
            }
        }
    }
    target
}

/// Whether `module` is installed for the running kernel. `modinfo` ignores `modprobe.d` rules, so
/// when it does not find `module` directly (as on Debian, where DKMS installs `nvidia-current-*`,
/// `nvidia-current-open-*`, or `nvidia-tesla-*-*` behind `install` rules), ask `modprobe` what it
/// would load and check that module with `modinfo`.
fn module_present(module: &str) -> bool {
    if built_for(module).is_some() {
        return true;
    }
    let Ok(out) = tool::on_host("modprobe")
        .args(["--show-depends", module])
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut target = None;
    for line in text.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix("install ") {
            target = install_target(rest);
        } else if let Some(rest) = line.strip_prefix("insmod ") {
            target = rest.split_whitespace().next();
        }
    }
    target.is_some_and(|name| built_for(name).is_some())
}

/// The system service the switch runs as.
const UNIT: &str = "pengvin-driver";
/// Where `pengvin driver keep` leaves its answer for the switch that waits for it.
const KEEP: &str = "/run/pengvin-driver-keep";
/// Where `pengvin driver nvidia` asks a waiting switch to go back at once.
const BACK: &str = "/run/pengvin-driver-back";
const UNDONE: &str = "/run/pengvin-driver-undone";
const HIDDEN: &str = "/run/pengvin-driver-hidden";
const FIRMWARE: &str = "/run/pengvin-firmware";
/// The folder the kernel looks for firmware in first.
const FIRMWARE_PATH: &str = "/sys/module/firmware_class/parameters/path";
/// How long a switch to Nouveau waits for a login, or `pengvin driver keep`, before it goes back.
const KEEP_SECONDS: u32 = 180;

/// A PCI slot name as sysfs writes it, such as `0000:01:00.0`, safe to put in a shell script as it is.
fn slot_name(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
}

/// The switch, run as root by a system service so it outlives the desktop it stops. `around` stops the desktop,
/// closes what still uses the cards, such as a desktop that runs as a user service and outlives the display manager,
/// and always starts the desktop again. When the cards do not reach the new driver, each goes back to the one it had.
/// A card that NVIDIA's driver refuses, such as one too old for it, goes back to Nouveau.
///
/// A screen capture that shared the picture of the kernel's text console, as a stream does when the desktop closes,
/// leaves a hold on Nouveau's module that lasts until the card is taken from it, also after that program has ended. A
/// module that is held does not unload, so `release` takes the cards from Nouveau first, once no program has one open.
/// If any module does not unload, `give_back` binds exactly those cards to Nouveau again. A probe would also hand
/// Nouveau the cards of NVIDIA's driver, which is unloaded by then.
///
/// Nouveau is the last to unload, so when a module does not, the cards' own Nouveau is still there. `restore` then first
/// only loads what is missing. Unloading Nouveau as well would replace a module PengVIn built with the system's, which a
/// small RTX 50 card may not start on.
///
/// Other programs can load NVIDIA's driver at any moment. Such a load can block the unloading of that driver or make
/// loading it fail, so on the way back to it Nouveau is unloaded first, and going back is tried a few times.
///
/// A switch to Nouveau then waits: a login after the login screen showed keeps it, as does `pengvin driver keep`.
/// Without either within `KEEP_SECONDS`, as when the screen stays dark or the session started by itself, or when
/// `pengvin driver nvidia` asks, it goes back the same way. A switch to NVIDIA's driver, which every restart loads
/// anyway, does not wait. `cards` pairs each card with the driver it goes back to. `root` is empty on a real machine,
/// and `wait` is `KEEP_SECONDS` there.
///
/// Whether a small RTX 50 card started is noted in `firmware`'s record, as the person who asked for the switch. One
/// failure on a kernel it has started on does not count. Once the newer firmware is wanted, the kernel finds it in a
/// copy under `/run` that is there only while the module loads, or while `give_back` binds cards to a module that asks
/// for it: Nouveau reads the firmware each time it takes a card. The files are read as that person, so a link leads to
/// nothing they cannot read, and only so far, so a file without an end holds nothing up. A card that is stuck from an
/// earlier failure is reset first. If that does not work, a failure says nothing about the firmware, so it is not noted.
/// Neither is what a card does after `give_back`, which binds it to the module it had.
fn script(
    root: &str,
    cards: &[(&str, Driver)],
    to: Driver,
    module: Option<&Path>,
    firmware: Option<&Firmware>,
    display_manager: bool,
    wait: u32,
) -> String {
    let manual = module.filter(|file| *file != Path::new(LOADED)).map_or_else(String::new, |file| quoted(&file.to_string_lossy()));
    let cards = cards.iter().map(|(slot, driver)| format!("{slot}={}", driver.rollback().name())).collect::<Vec<_>>().join(" ");
    let path = |path: PathBuf| quoted(&path.to_string_lossy());
    let ours = module == Some(Path::new(LOADED));
    let record = firmware.filter(|_| ours).map_or_else(String::new, |firmware| path(firmware.record()));
    let newer = u8::from(ours && firmware.is_some_and(Firmware::wanted));
    let folder = firmware.map_or_else(String::new, |firmware| path(firmware.folder()));
    let names = firmware::FILES.map(|(name, _)| name).join(" ");
    let sums = firmware::FILES.map(|(name, sha256)| format!("{sha256}  {name}")).join("\n");
    let (standard, newest) = (firmware::STANDARD, firmware::NEWER);
    // SAFETY: neither call takes an argument or can fail.
    let (uid, gid) = unsafe { (libc::getuid(), libc::getgid()) };
    let player = format!("--reuid {uid} --regid {gid} --clear-groups");
    let root = quoted(root);
    let signed = u8::from(signed_only());
    let waits = u8::from(to != Driver::Nvidia);
    let to = to.name();
    let dm = u8::from(display_manager);
    let icds = SYSTEM_ICD_DIRS.join(" ");
    format!(
        r#"set -u
root={root}
cards="{cards}"
keep="$root{KEEP}"
back="$root{BACK}"
undone="$root{UNDONE}"
hidden="$root{HIDDEN}"
record={record}
folder={folder}
firmware="$root{FIRMWARE}"
firmware_path="$root{FIRMWARE_PATH}"
previous=""
manual={manual}
incoming="$root{LOADED}"
newer={newer}
saved="$root/run/pengvin-driver-previous.ko"
staged=""
log() {{ echo "pengvin driver: $*"; }}
slots() {{ for c in $cards; do echo "$c" | sed 's/=.*//'; done; }}
had() {{ for c in $cards; do echo "$c" | sed 's/.*=//'; done; }}
driver() {{ l=$(readlink "$root/sys/bus/pci/devices/$1/driver" 2>/dev/null) && basename "$l"; }}
now() {{ for s in $(slots); do echo "$s $(driver "$s" || echo none)"; done | tr '\n' ' '; }}
claim() {{ for c in $cards; do case ${{1:-$(echo "$c" | sed 's/.*=//')}} in nouveau|file) d=nouveau ;; *) d= ;; esac; echo "$d" > "$root/sys/bus/pci/devices/$(echo "$c" | sed 's/=.*//')/driver_override"; done; }}
bound() {{ for s in $(slots); do [ -n "$(driver "$s")" ] || return 1; done; }}
wait_bound() {{ for _ in $(seq 25); do bound && return 0; sleep 0.4; done; return 1; }}
on() {{ for s in $(slots); do [ "$(driver "$s")" = "$1" ] || return 1; done; }}
any_on() {{ for s in $(slots); do [ "$(driver "$s")" = "$1" ] && return 0; done; return 1; }}
loaded() {{ [ -e "$root/sys/module/$1" ]; }}
consoles() {{ for v in "$root"/sys/class/vtconsole/vtcon*; do grep -q 'frame buffer' "$v/name" 2>/dev/null && echo "$1" > "$v/bind"; done; }}
settle() {{ for m in nvidia_drm nouveau; do for _ in $(seq 25); do [ "$(cat "$root/sys/module/$m/refcnt" 2>/dev/null || echo 0)" = 0 ] && break; sleep 0.4; done; done; }}
nodes() {{ for s in $(slots); do for n in "$root/sys/bus/pci/devices/$s/drm/"card* "$root/sys/bus/pci/devices/$s/drm/"renderD*; do [ -e "$n" ] && echo "/dev/dri/$(basename "$n")"; done; done; }}
uses() {{ for fd in "$1"/fd/*; do t=$(readlink "$fd" 2>/dev/null) || continue; case $t in /dev/nvidia*) return 0 ;; esac; for x in $2; do [ "$t" = "$x" ] && return 0; done; done; return 1; }}
holders() {{ n=$(nodes); for p in "$root"/proc/[0-9]*; do case $(cat "$p/comm" 2>/dev/null) in systemd|systemd-logind) continue ;; esac; [ "$(basename "$p")" = $$ ] || ! uses "$p" "$n" || basename "$p"; done; }}
stopped_sys=""
stop_owners() {{
    for p in $1; do
        cg=$(sed -n 's/^0:://p' "$root/proc/$p/cgroup" 2>/dev/null) || continue
        case $cg in
            /system.slice/*.service)
                unit=${{cg##*/}}
                case $unit in {UNIT}.service|display-manager.service|nvidia-persistenced.service|nvidia-powerd.service) continue ;; esac
                case " $stopped_sys " in *" $unit "*) continue ;; esac
                log "stopping service $unit"
                systemctl stop "$unit" 2>/dev/null && stopped_sys="$stopped_sys $unit"
                ;;
            /user.slice/user-*.slice/user@*.service/*.service)
                uid=${{cg#/user.slice/user-}}
                uid=${{uid%%.slice/*}}
                unit=${{cg##*/}}
                log "stopping user $uid service $unit"
                systemctl --machine="${{uid}}@.host" --user stop "$unit" 2>/dev/null
                ;;
        esac
    done
}}
close() {{
    pids=$(holders)
    [ -n "$pids" ] || return 0
    stop_owners "$pids"
    pids=$(holders)
    [ -n "$pids" ] || return 0
    log "closing what still uses the cards: $(for p in $pids; do cat "$root/proc/$p/comm" 2>/dev/null; done | tr '\n' ' ')"
    env kill $pids 2>/dev/null
    for _ in $(seq 25); do [ -n "$(holders)" ] || return 0; sleep 0.4; done
    env kill -9 $(holders) 2>/dev/null
}}
probe() {{ for s in $(slots); do [ -n "$(driver "$s")" ] || echo "$s" > "$root/sys/bus/pci/drivers_probe" 2>/dev/null; done; }}
load_file() {{
    chcon -t modules_object_t "$incoming" 2>/dev/null
    modprobe -a $(modinfo -F depends "$incoming" | tr , ' ') && insmod "$incoming" && mv -f "$incoming" "$root{ACTIVE}"
}}
load() {{ case $1 in nvidia) modprobe nvidia_drm && modprobe nvidia_uvm ;; nouveau) modprobe nouveau ;; file) load_file ;; none) true ;; esac && probe; }}
released=""
release() {{ [ -n "$(holders)" ] || for s in $(slots); do [ "$(driver "$s")" != nouveau ] || {{ echo "$s" > "$root/sys/bus/pci/devices/$s/driver/unbind" && released="$released $s"; }}; done; }}
give_back() {{
    loaded nouveau || released=""
    [ -n "$released" ] || return 0
    record=""
    case $(cat "$root/sys/module/nouveau/version" 2>/dev/null) in
        *-{NEWER_FIRMWARE_PROFILE}-*) offer || log "the newer firmware its module asks for could not be prepared" ;;
    esac
    for s in $released; do echo "$s" > "$root/sys/bus/pci/drivers/nouveau/bind"; done
    released=""
    withdraw
}}
drop() {{
    release
    for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia nouveau; do
        if loaded "$m" && ! rmmod "$m"; then give_back; return 1; fi
    done
    released=""
}}
widen() {{
    for s in $(slots); do
        card="$root/sys/bus/pci/devices/$s"
        sizes=$(cat "$card/resource1_resize" 2>/dev/null) || continue
        old=$(sed -n 2p "$card/resource" | {{ read -r from to _; echo $((($to - $from + 1) >> 20)); }})
        new=$old
        for n in $(seq 31 -1 0); do
            [ $((1 << n)) -gt "$old" ] || break
            [ $((0x$sizes >> n & 1)) = 1 ] || continue
            if echo $n 2>/dev/null > "$card/resource1_resize"; then new=$((1 << n)); break; fi
        done
        [ "$new" = "$old" ] || log "the processor reaches $new MB of $s, up from $old MB"
    done
    return 0
}}
reach() {{
    wait_bound
    if [ "$1" = nvidia ] && ! bound; then
        for s in $(slots); do [ -n "$(driver "$s")" ] || log "NVIDIA's driver did not take $s, so it goes back to Nouveau"; done
        load_back
        wait_bound
    fi
    case $1 in nvidia) bound && any_on nvidia ;; *) on nouveau ;; esac
}}
revive() {{
    for s in $(slots); do
        [ -z "$(driver "$s")" ] || continue
        card=$(readlink -f "$root/sys/bus/pci/devices/$s")
        log "no driver could start $s, so the card is reset"
        if [ -d "$card" ]; then
            for way in "${{card%/*}}/reset_subordinate" "$card/reset"; do
                [ -e "$way" ] && echo 1 > "$way" && continue 2
            done 2>/dev/null
        fi
        log "$s could not be reset"
        unreset=1
    done
}}
# Whether NVIDIA's driver could still take one of the cards that had it.
wanted() {{ for c in $cards; do case $c in *=nvidia) [ "$(driver "${{c%=*}}")" = nouveau ] || return 0 ;; esac; done; return 1; }}
returned() {{
    for c in $cards; do case $c in *=none) ;; *) [ "$(driver "${{c%=*}}")" = "${{c#*=}}" ] || return 1 ;; esac; done
    [ -z "$previous" ] || [ "$(cat "$root/sys/module/nouveau/version" 2>/dev/null)" = "$previous" ] || return 1
    ! any_on nvidia || {{ loaded nvidia_drm && loaded nvidia_uvm; }}
}}
verified() {{
    [ "$(readlink "$firmware/nvidia/gb207")" = gb206 ] &&
        (cd "$firmware/nvidia/gb206/gsp" && echo "{sums}" | sha256sum -c --status)
}}
stage() {{
    [ -z "$staged" ] || return 0
    if verified; then staged=1; return 0; fi
    [ -n "$folder" ] || return 1
    rm -rf "$firmware"
    mkdir -m 700 "$firmware" && mkdir -p "$firmware/nvidia/gb206/gsp" && ln -s gb206 "$firmware/nvidia/gb207" || return 1
    for f in {names}; do timeout 30 setpriv {player} head -c 100M "$folder/$f" > "$firmware/nvidia/gb206/gsp/$f" || return 1; done
    verified || return 1
    chcon -R --reference="$root/lib/firmware" "$firmware" 2>/dev/null
    staged=1
}}
offer() {{
    stage || return 1
    location=$(cat "$firmware_path") || return 1
    case $location in
        "$firmware") return 0 ;;
        "") printf %s "$firmware" > "$firmware_path" ;;
        *) log "this system has its own firmware folder"; return 1 ;;
    esac
}}
withdraw() {{
    [ "$(cat "$firmware_path" 2>/dev/null)" != "$firmware" ] || printf '\0' > "$firmware_path"
}}
remember() {{
    any_on nouveau || return 0
    running=$(cat "$root/sys/module/nouveau/version" 2>/dev/null)
    case "$running" in *-{NEWER_FIRMWARE_PROFILE}-*) ;; *) return 0 ;; esac
    case "$running" in *[!a-zA-Z0-9_-]*) return 1 ;; esac
    kernel=$(uname -r)
    source=$(cat "$root/sys/module/nouveau/srcversion" 2>/dev/null)
    for candidate in "$root{ACTIVE}" "$root{TRUSTED}/$kernel-$running.ko"; do
        [ -f "$candidate" ] || continue
        rm -f "$saved"
        cp "$candidate" "$saved" || return 1
        [ "$(modinfo -F version "$saved")" = "$running" ] || continue
        [ "$(modinfo -F vermagic "$saved" | cut -d' ' -f1)" = "$kernel" ] || continue
        [ -z "$source" ] || [ "$(modinfo -F srcversion "$saved")" = "$source" ] || continue
        [ {signed} = 0 ] || [ -n "$(modinfo -F signer "$saved")" ] || continue
        chcon -t modules_object_t "$saved" 2>/dev/null
        previous=$running
        offer || return 1
        withdraw
        return 0
    done
    return 1
}}
load_back() {{
    if [ -z "$previous" ]; then load nouveau; return; fi
    offer || return 1
    if ! loaded nouveau; then
        modprobe -a $(modinfo -F depends "$saved" | tr , ' ') && insmod "$saved"
    fi
    if [ "$(cat "$root/sys/module/nouveau/version" 2>/dev/null)" = "$previous" ]; then
        probe
        wait_bound
        ln -f "$saved" "$root{ACTIVE}"
    fi
    withdraw
}}
stuck() {{ for s in $(slots); do dmesg | grep -q "nouveau $s: gsp: .*init failed" && ! timeout 10 nvidia-smi -i "$s" > /dev/null 2>&1 && return 0; done; return 1; }}
said() {{ dmesg | sed -n "/$mark\$/,\$p" | grep "nouveau $1: " | grep -q "$2"; }}
write() {{ setpriv {player} sh -c 'echo "$1" > "$2.new" && sync "$2.new" && mv "$2.new" "$2"' sh "$1" "$record"; }}
note() {{
    [ -n "$record" ] || return 0
    noted=$(cat "$record" 2>/dev/null)
    for s in $(slots); do
        said "$s" 'NVIDIA GB20[67] ' || continue
        if [ {newer} = 1 ]; then
            [ "$1" = started ] || ! said "$s" 'gsp: .*init failed' || write {newest}
        elif [ "$noted" != {standard} ] && [ "$noted" != {newest} ]; then
            if [ "$1" = started ]; then
                write "started $(uname -r)"
            elif [ "$noted" != "started $(uname -r)" ] && [ -z "$(cat "$firmware_path")" ] && said "$s" 'gsp:msg fn:4097 .*res:0x65'; then
                write {standard}
            fi
        fi
    done
}}
restore() {{
    claim ""
    for n in 1 2 3 4 5; do
        if [ -n "$intact" ]; then
            intact=""
        else
            if had | grep -qx nvidia && loaded nouveau; then rmmod nouveau; fi
            drop || [ $n != 5 ] || log "a driver did not unload: $(holders | tr '\n' ' ')"
        fi
        wanted && load nvidia
        had | grep -qx nouveau && load_back
        [ $n != 1 ] || wait_bound
        returned && break
        sleep 0.4
    done
    if [ -n "$previous" ] && ! bound; then
        for c in $cards; do
            case $c in *=nouveau) ;; *) continue ;; esac
            slot=${{c%=*}}
            [ -z "$(driver "$slot")" ] || continue
            log "the previous Nouveau module could not start $slot, trying NVIDIA's driver"
            override="$root/sys/bus/pci/devices/$slot/driver_override"
            echo nvidia > "$override" || continue
            if modprobe nvidia_drm && modprobe nvidia_uvm && [ -z "$(driver "$slot")" ]; then
                echo "$slot" > "$root/sys/bus/pci/drivers_probe" 2>/dev/null
            fi
            echo > "$override"
        done
        wait_bound
    fi
    bound || log "a card still has no driver after recovery"
    if ! returned && {{ [ -z "$previous" ] || ! bound || any_on nouveau; }}; then
        echo stuck > "$undone"
    elif [ -n "$reason" ] && {{ any_on nvidia || [ "$reason" = restart ]; }}; then
        echo "$reason" > "$undone"
    elif ! returned; then
        echo replaced > "$undone"
    fi
    log "the NVIDIA cards run: $(now)"
    returned
}}
move() {{
    claim "$1"
    intact=1
    if drop && intact="" && {{ [ -z "$stuck" ] || revive; }} && {{ [ "$1" = nvidia ] || widen; }} && load "$1" && reach "$1"; then withdraw; log "the NVIDIA cards run $(driver "$(slots | head -n 1)")"; note started; return 0; fi
    withdraw
    log "the switch failed with the cards on: $(now), so each goes back to the driver it had"
    if [ -n "$unreset" ]; then reason=restart; else note failed; fi
    close
    revive
    restore
    return 1
}}
hide() {{
    for icds in {icds}; do for d in "$root$icds" "$root${{icds%icd.d}}implicit_layer.d"; do
        files=$(grep -ls libGLX_nvidia "$d"/*.json) || continue
        mkdir -p "$hidden$d/new" "$hidden$d/work"
        chcon --reference="$d" "$hidden$d/new" 2>/dev/null
        if mount -t overlay pengvin-driver -o "lowerdir=$d,upperdir=$hidden$d/new,workdir=$hidden$d/work" "$d"; then
            rm -f $files
        else
            rm -rf "$hidden$d"
            for f in $files; do mount --bind /dev/null "$f"; done
        fi
        log "hiding NVIDIA's Vulkan from the desktop: $(echo $files)"
    done; done
}}
show() {{
    for icds in {icds}; do for d in "$root$icds" "$root${{icds%icd.d}}implicit_layer.d"; do
        for f in "$d"/*.json; do [ -c "$f" ] && umount -l "$f"; done
        [ -d "$hidden$d" ] && umount -l "$d" 2>/dev/null
    done; done
    rm -rf "$hidden"
}}
services="nvidia-persistenced nvidia-powerd"
around() {{
    stopped_sys=""
    for unit in $services; do systemctl stop "$unit" 2>/dev/null; done
    [ {dm} = 0 ] || systemctl stop display-manager
    close
    consoles 0
    release
    settle
    "$@"
    result=$?
    consoles 1
    if any_on nvidia; then show; else hide; fi
    if any_on nvidia; then for unit in $services; do systemctl is-enabled -q "$unit" 2>/dev/null && systemctl start "$unit"; done; fi
    for unit in $stopped_sys; do systemctl start "$unit" 2>/dev/null; done
    [ {dm} = 0 ] || systemctl start display-manager
    return $result
}}
sessions() {{ loginctl list-sessions --no-legend 2>/dev/null | while read -r id _; do echo "$id"; done | tr '\n' ' '; }}
rm -f "$keep" "$back" "$undone"
finish() {{
    withdraw
    rm -f "$saved"
    [ -z "$manual" ] || rm -f "$incoming"
    case $(cat "$root/sys/module/nouveau/version" 2>/dev/null) in
        *-{NEWER_FIRMWARE_PROFILE}-*) [ -n "$staged" ] || verified || rm -rf "$firmware" ;;
        *) rm -rf "$firmware" ;;
    esac
}}
trap finish EXIT
if ! remember; then
    log "cannot restore the running Nouveau module and its firmware, so nothing changed"
    echo restore > "$undone"
    exit 1
fi
before=$(sessions)
reason=failed
unreset=
stuck=
[ -n "$record" ] && stuck && stuck=1
if [ -n "$manual" ]; then
    rm -f "$incoming" || exit 1
    (umask 077; timeout 30 setpriv {player} cat "$manual" > "$incoming") || exit 1
    [ "$(modinfo -F name "$incoming")" = nouveau ] || exit 1
    [ "$(modinfo -F vermagic "$incoming" | cut -d' ' -f1)" = "$(uname -r)" ] || exit 1
    case $(modinfo -F version "$incoming") in *-{NEWER_FIRMWARE_PROFILE}-*) newer=1 ;; esac
fi
if [ "$newer" = 1 ] && ! offer; then
    withdraw
    log "the newer firmware could not be prepared, so nothing changed"
    echo firmware > "$undone"
    exit 1
fi
mark="pengvin driver: switch $$"
[ -z "$record" ] || echo "$mark" > "$root/dev/kmsg"
around move {to} || exit 1
[ {waits} = 1 ] || exit 0
greeted=0
why="nobody logged in after the login screen within {wait} seconds"
for _ in $(seq {wait}); do
    sleep 1
    if [ -e "$keep" ]; then rm -f "$keep"; log "kept"; exit 0; fi
    if [ -e "$back" ]; then rm -f "$back"; why="going back as asked"; break; fi
    for id in $(sessions); do
        case " $before " in *" $id "*) continue ;; esac
        case $(loginctl show-session "$id" -p Class --value) in
            greeter) greeted=1 ;;
            user) if [ $greeted = 1 ]; then case $(loginctl show-session "$id" -p Type --value) in wayland|x11) log "kept: someone logged in to the desktop"; exit 0 ;; esac; fi ;;
        esac
    done
done
log "$why, so each card goes back to the driver it had"
[ "$why" = "going back as asked" ] && reason= || reason=late
around restore || exit 1
[ -n "$reason" ] || log "went back as asked"
"#
    )
}

/// A switch that nothing seen on this computer rules out.
struct Prepared {
    build: Option<(String, Vec<u8>)>,
    script: String,
    had: Vec<Driver>,
    display_manager: bool,
    /// A firmware folder that a card runs much slower without.
    slower: Option<String>,
}

impl Prepared {
    fn command(&self) -> Vec<&str> {
        let mut command = match &self.build {
            Some((build, _)) => vec!["/bin/sh", "-c", build, "sh"],
            None => Vec::new(),
        };
        command.extend(["systemd-run", "--unit=pengvin-driver", "--collect", "--quiet", "/bin/sh", "-c", &self.script]);
        command
    }
}

/// Whether sysfs has a `driver_override` reserving this PCI device for another driver (for example `vfio-pci`
/// for a VM). Linux prints `(null)` when no override is set; `nouveau` and `nvidia` stay switchable so an
/// interrupted switch can still recover.
fn reserved_override(sysfs: &Path) -> bool {
    std::fs::read_to_string(sysfs.join("driver_override")).ok().is_some_and(|text| {
        let name = text.trim();
        !name.is_empty() && !matches!(name, "(null)" | "nouveau" | "nvidia")
    })
}

/// The NVIDIA cards a switch moves, with the driver each is on.
fn movable(gpus: &[Gpu]) -> Vec<(&Gpu, Driver)> {
    gpus.iter()
        .filter(|gpu| gpu.vendor == NVIDIA)
        .filter_map(|gpu| {
            let module = module_of(gpu);
            if module == Module::Unbound && reserved_override(&gpu.sysfs) {
                return None;
            }
            Some((gpu, Driver::of(&module)?))
        })
        .collect()
}

fn prepare(to: Driver, module: Option<&Path>, built: Option<&Built>, firmware: Option<&Firmware>) -> Result<Prepared, String> {
    // The service runs in /, so a relative path would name another file there.
    let module = match module.map(|file| (file, std::fs::canonicalize(file))) {
        Some((_, Ok(file))) if file.is_file() => Some(file),
        Some((file, _)) => return Err(format!("There is no Nouveau module at {}.", file.display())),
        None => None,
    };
    let gpus = super::driver::gpus();
    let cards = movable(&gpus);
    let slots: Vec<String> = cards
        .iter()
        .filter_map(|(gpu, _)| gpu.sysfs.file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .collect();
    if slots.len() != cards.len() || !slots.iter().all(|slot| slot_name(slot)) {
        return Err("An NVIDIA card has a PCI address PengVIn cannot read.".to_owned());
    }
    let had: Vec<Driver> = cards.iter().map(|(_, driver)| *driver).collect();
    let kernel = running();
    let mut absent = MissingFirmware::all(&cards, &kernel);
    if built.is_some_and(|built| built.firmware.wanted()) {
        // GB206 and GB207 do without the system's firmware when PengVIn downloaded the newer one for them.
        absent.retain(|missing| !["gb206", "gb207"].iter().any(|chip| missing.folder.ends_with(chip)));
    }
    let slower = absent.iter().find(|missing| !missing.needed() && to != Driver::Nvidia).map(|missing| missing.folder.clone());
    let machine = Machine {
        desktop_nvk: desktop_nvk(&tool::host()),
        missing: ["nvidia_drm", "nvidia_uvm", "nouveau"].into_iter().filter(|name| !module_present(name)).collect(),
        firmware: absent,
        kernels: module.as_ref().map(|file| (built_for(&file.to_string_lossy()).unwrap_or_default(), kernel)),
        signed_only: signed_only(),
        signing_key: has_signing_key(&tool::host()),
        from_file: built.is_none(),
    };
    if let Some(refusal) = refusal(&had, to, &machine) {
        return Err(refusal.to_string());
    }
    let back: Vec<_> = slots.iter().map(String::as_str).zip(had.iter().copied()).collect();
    let display_manager = tool::on_host("systemctl")
        .args(["cat", "display-manager.service"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    let build = match built {
        Some(built) => Some((build(built, machine.signed_only), built.sources()?)),
        None => None,
    };
    let module = if build.is_some() { Some(Path::new(LOADED)) } else { module.as_deref() };
    // systemd fills in `${...}` in a service's command itself, unless each dollar sign is doubled.
    let script = script("", &back, to, module, firmware, display_manager, KEEP_SECONDS).replace('$', "$$");
    Ok(Prepared { build, script, had, display_manager, slower })
}

pub enum Asked {
    Done,
    Dismissed,
    Failed(String),
}

/// Asks for the administrator's password in a window, then moves the cards to the Nouveau module in `module`, or back
/// to NVIDIA's driver without one. The desktop ends a moment later.
pub fn ask(module: Option<&Built>, firmware: Option<&Firmware>, building: impl FnOnce()) -> Asked {
    let waiting = pending();
    if waiting && module.is_some() {
        return Asked::Failed(en("A switch is still waiting for you to log in.").to_owned());
    }
    let mut command = tool::on_host("pkexec");
    if waiting {
        command.args(["touch", BACK]);
        return as_root(command);
    }
    let to = if module.is_some() { Driver::File } else { Driver::Nvidia };
    let prepared = match prepare(to, None, module, firmware) {
        Ok(prepared) if !prepared.display_manager => {
            return Asked::Failed(en("This PC has no login screen to come back to. Use “pengvin driver” from a console.").to_owned());
        }
        Ok(prepared) => prepared,
        Err(why) => return Asked::Failed(why),
    };
    command.args(prepared.command());
    match prepared.build {
        Some((_, sources)) => build_as_root(command, sources, building),
        None => as_root(command),
    }
}

/// Keeps the switch that is waiting, for a desktop that came back without a login screen.
pub fn keep() -> Asked {
    let mut command = tool::on_host("pkexec");
    command.args(["touch", KEEP]);
    as_root(command)
}

/// Why pkexec gave no administrator rights, where it says so. It returns 127 for every reason but a closed window.
pub fn refused(said: &str) -> Option<&'static str> {
    if said.contains("Not authorized") {
        Some(en("The password was wrong, or this account can’t act as administrator."))
    } else if said.contains("authentication agent") {
        Some(en("This desktop didn’t ask for your password."))
    } else {
        None
    }
}

fn as_root(mut command: Command) -> Asked {
    match command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn() {
        Ok(child) => finished(child),
        Err(error) => Asked::Failed(error.to_string()),
    }
}

fn hand(child: &mut Child, sources: Vec<u8>) {
    if let Some(mut stdin) = child.stdin.take() {
        std::thread::spawn(move || {
            let _ = std::io::Write::write_all(&mut stdin, &sources);
        });
    }
}

fn build_as_root(mut command: Command, sources: Vec<u8>, building: impl FnOnce()) -> Asked {
    use std::io::{BufRead, BufReader};
    let mut child = match command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Ok(child) => child,
        Err(error) => return Asked::Failed(error.to_string()),
    };
    hand(&mut child, sources);
    let mut line = String::new();
    if let Some(stdout) = child.stdout.take()
        && BufReader::new(stdout).read_line(&mut line).is_ok()
        && line.trim() == BUILDING
    {
        building();
    }
    finished(child)
}

fn finished(child: Child) -> Asked {
    const DISMISSED: i32 = 126;
    let output = match child.wait_with_output() {
        Ok(output) => output,
        Err(error) => return Asked::Failed(error.to_string()),
    };
    match output.status.code() {
        Some(0) => Asked::Done,
        Some(DISMISSED) => Asked::Dismissed,
        _ => {
            let said = String::from_utf8_lossy(&output.stderr);
            tracing::warn!(status = %output.status, said = %said.trim(), "the driver switch did not start");
            Asked::Failed(refused(&said).or(said.lines().next()).unwrap_or(en("The switch did not start.")).to_owned())
        }
    }
}

fn sudo_with(args: &[&str], input: Vec<u8>) -> bool {
    let child = tool::on_host("sudo").args(args).stdin(Stdio::piped()).stdout(Stdio::null()).spawn();
    child.is_ok_and(|mut child| {
        hand(&mut child, input);
        child.wait().is_ok_and(|status| status.success())
    })
}

fn sudo(args: &[&str]) -> bool {
    tool::on_host("sudo").args(args).status().is_ok_and(|status| status.success())
}

/// How the last switch ended, if it was not kept. `switching`: the launcher offers the switch again.
pub fn undone(switching: bool) -> Option<&'static str> {
    match std::fs::read_to_string(tool::host().join(UNDONE.trim_start_matches('/'))).ok()?.trim() {
        "stuck" => Some(en("The previous driver didn’t come back. Restart your PC.")),
        "replaced" => Some(en("Your previous driver didn’t start, so NVIDIA’s is running.")),
        _ if !switching => None,
        "late" => Some(en("Nobody kept the driver within 3 minutes, so NVIDIA’s came back.")),
        "restart" => Some(en("Restart your PC, then switch the driver.")),
        "restore" => Some(en("PengVIn couldn’t save the current driver for recovery, so nothing changed.")),
        "firmware" => Some(en("PengVIn couldn’t use the newer firmware, so nothing changed.")),
        "failed" => Some(en("The switch failed, so NVIDIA’s driver came back.")),
        _ => None,
    }
}

const SWITCH_LINES: usize = 300;
const BUILD_LINES: usize = 60;

pub fn build_log(why: &str) -> String {
    if why != UNBUILT {
        return String::new();
    }
    let log = tool::host().join(TRUSTED.trim_start_matches('/')).join("build.log");
    let text = std::fs::read(log).map(|text| String::from_utf8_lossy(&text).into_owned()).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(BUILD_LINES)..].join("\n") + "\n"
}

pub struct Switched {
    pub at: u64,
    pub log: String,
}

struct Said {
    at: u64,
    boot: String,
    run: String,
    text: String,
}

fn journal(args: &[&str]) -> Vec<Said> {
    let output = tool::on_host("journalctl")
        .args(["--no-pager", "--quiet", "--output=json"])
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    let Ok(output) = output else { return Vec::new() };
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| {
            let entry: serde_json::Value = serde_json::from_str(line).ok()?;
            let field = |name: &str| entry[name].as_str().map(str::to_owned);
            Some(Said {
                at: field("__REALTIME_TIMESTAMP")?.parse().ok()?,
                boot: field("_BOOT_ID")?,
                run: field("INVOCATION_ID").or_else(|| field("_SYSTEMD_INVOCATION_ID")).unwrap_or_default(),
                text: field("MESSAGE")?.lines().next()?.chars().take(300).collect(),
            })
        })
        .collect()
}

/// Older versions only logged "asked to go back", not whether it worked.
fn settled(text: &str) -> bool {
    text.strip_prefix("pengvin driver: ").is_some_and(|text| {
        text.starts_with("kept")
            || text == "went back as asked"
            || text.starts_with("asked to go back")
            || text == "the NVIDIA cards run nvidia"
    })
}

pub fn machine() -> String {
    let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    let mut text = format!("Linux: {}\n", kernel.trim());
    let cards = std::fs::read_dir(tool::host().join("proc/driver/nvidia/gpus")).into_iter().flatten().flatten();
    for card in cards {
        let about = std::fs::read_to_string(card.path().join("information")).unwrap_or_default();
        for line in about.lines() {
            if let Some((name, value)) = line.split_once(':')
                && matches!(name.trim(), "Model" | "Video BIOS" | "GPU Firmware")
            {
                text += &format!("{}: {}\n", name.trim(), value.trim());
            }
        }
    }
    text
}

pub fn failed_switch() -> Option<Switched> {
    if pending() {
        return None;
    }
    let mut said = journal(&["--since=-7d", "--unit", UNIT]);
    let last = said.last()?;
    let (boot, run) = (last.boot.clone(), last.run.clone());
    said.retain(|line| line.boot == boot && line.run == run);
    if said.iter().any(|line| settled(&line.text)) {
        return None;
    }
    let (from, to) = (said.first()?.at, said.last()?.at);
    let (since, until) = (format!("--since=@{}", from / 1_000_000), format!("--until=@{}", to / 1_000_000 + 60));
    let kernel = journal(&["--dmesg", &format!("--boot={boot}"), &since, &until]);
    said.retain(|line| !line.text.contains("/bin/sh"));
    said.extend(kernel.into_iter().filter_map(|mut line| {
        let text = line.text.to_lowercase();
        ["nouveau", "nvidia", "nvrm", "gsp"].iter().any(|name| text.contains(name)).then(|| {
            line.text.insert_str(0, "kernel: ");
            line
        })
    }));
    said.sort_by_key(|line| line.at);
    let mut log = machine() + "\n";
    for line in said.iter().take(SWITCH_LINES) {
        log += &format!("{:7.1} s  {}\n", line.at.saturating_sub(from) as f64 / 1e6, line.text);
    }
    Some(Switched { at: from / 1_000_000, log })
}

/// Whether a switch to Nouveau waits to be kept.
pub fn pending() -> bool {
    tool::on_host("systemctl").args(["is-active", "-q", UNIT]).status().is_ok_and(|status| status.success())
}

/// Switches the NVIDIA cards between NVIDIA's driver and Nouveau without a reboot: the desktop is stopped and
/// started again, so the person logs in again on the same screen.
pub fn switch(args: Args) -> std::process::ExitCode {
    use std::io::Write;
    let to = match (args.to, &args.module) {
        (Choice::Keep, _) => {
            if !pending() {
                eprintln!("No switch is waiting to be kept.");
                return std::process::ExitCode::from(2);
            }
            if sudo(&["touch", KEEP]) {
                return std::process::ExitCode::SUCCESS;
            }
            eprintln!("The switch could not be kept, so it goes back after three minutes.");
            return std::process::ExitCode::from(10);
        }
        (Choice::Nvidia, _) if pending() => {
            if sudo(&["touch", BACK]) {
                println!("The cards go back to the driver they had. Log in again once the login screen shows.");
                return std::process::ExitCode::SUCCESS;
            }
            eprintln!("The waiting switch could not be asked to go back.");
            return std::process::ExitCode::from(10);
        }
        (_, _) if pending() => {
            eprintln!("A switch is still waiting: keep it with `pengvin driver keep`, or undo it with `pengvin driver nvidia`.");
            return std::process::ExitCode::from(2);
        }
        (Choice::Nvidia, _) => Driver::Nvidia,
        (Choice::Nouveau, Some(_)) => Driver::File,
        (Choice::Nouveau, None) if args.patched => Driver::File,
        (Choice::Nouveau, None) => Driver::Nouveau,
    };
    let resolved = args.layers.asked(Vec::new()).and_then(|asked| asked.resolve());
    let firmware = resolved.as_ref().ok().map(|resolved| Firmware::of(&resolved.settings));
    let built = match resolved {
        _ if !args.patched || to != Driver::File => None,
        Ok(resolved) => Some(Built::of(&resolved.settings)),
        Err(failure) => {
            eprintln!("{failure}");
            return std::process::ExitCode::from(failure.code());
        }
    };
    if built.as_ref().is_some_and(|built| !built.current()) {
        eprintln!("PengVIn's Nouveau module is not set up for this kernel: run `pengvin setup nouveau` first.");
        return std::process::ExitCode::from(12);
    }
    let prepared = match prepare(to, args.module.as_deref(), built.as_ref(), firmware.as_ref()) {
        Ok(prepared) => prepared,
        Err(why) => {
            eprintln!("{why}");
            return std::process::ExitCode::from(2);
        }
    };
    let Prepared { build, script, had, display_manager, slower } = &prepared;
    if let Some(folder) = slower {
        eprintln!("The card may run much slower on Nouveau: its firmware is missing from {folder}.");
    }
    if args.dry_run {
        print!("{script}");
        return std::process::ExitCode::SUCCESS;
    }
    if had.contains(&Driver::File) {
        eprintln!("If the switch fails, PengVIn restores Nouveau.");
    }
    let question = match (to, display_manager) {
        (Driver::Nvidia, _) => {
            "Programs using the NVIDIA cards close, and you are logged out, while the cards switch. Continue? [y/N] "
        }
        (_, true) => {
            "Programs using the NVIDIA cards close, and you are logged out, while the cards switch. Log in again within \
             three minutes to keep the switch; otherwise the cards switch back. If the desktop does not work, run \
             `pengvin driver nvidia` from a text console (Ctrl+Alt+F3), or restart the computer. Continue? [y/N] "
        }
        (_, false) => {
            "Programs using the NVIDIA cards close, including a desktop started from a console, while the cards \
             switch. Run `pengvin driver keep` within three minutes to keep the switch; otherwise the cards switch \
             back. Continue? [y/N] "
        }
    };
    print!("{question}");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    if std::io::stdin().read_line(&mut answer).is_err() || !answer.trim().eq_ignore_ascii_case("y") {
        return std::process::ExitCode::SUCCESS;
    }
    let switched = match build {
        Some((_, sources)) => {
            println!("The first switch on a kernel builds the module, which takes a few minutes.");
            sudo_with(&prepared.command(), sources.clone())
        }
        None => sudo(&prepared.command()),
    };
    if switched {
        println!("Switching. `journalctl -u {UNIT}` shows how it went.");
        std::process::ExitCode::SUCCESS
    } else {
        eprintln!("The switch did not start.");
        std::process::ExitCode::from(10)
    }
}

fn module_of(gpu: &Gpu) -> Module {
    module(&gpu.sysfs, Path::new("/dev/dri"))
}
