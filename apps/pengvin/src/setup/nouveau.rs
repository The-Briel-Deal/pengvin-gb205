//! The patched Nouveau module NVK needs to share the title's memory with an NVIDIA card, built for the running kernel.

use std::path::{Path, PathBuf};
use std::process::Command;

use pengvin_core::config::en;
use pengvin_core::gpu::{self, Gpu, NVIDIA};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use super::firmware::Firmware;
use super::sdk::{self, Download};
use super::tool::{self, Need, tool};
use crate::run::Reporter;
use crate::run::failure::{At, Failure};
use crate::settings::Settings;

macro_rules! patches {
    ($($name:literal),* $(,)?) => {
        [$(($name, include_bytes!(concat!("../../../../patches/nvidia/", $name)).as_slice())),*]
    };
}

const FILES: [(&str, &[u8]); 26] = patches![
    "build-nouveau.sh",
    "nouveau.sed",
    "nouveau.patch",
    "nouveau-pages.patch",
    "nouveau-queue.patch",
    "nouveau-copies.patch",
    "nouveau-clocks.patch",
    "nouveau-l2.patch",
    "nouveau-beside.patch",
    "nouveau-page-switch.patch",
    "nouveau-page-waits.patch",
    "nouveau-page-order.patch",
    "nouveau-page-faults.patch",
    "nouveau-page-refs.patch",
    "nouveau-preempt.patch",
    "nouveau-card-memory.patch",
    "nouveau-ram-in-l2.patch",
    "nouveau-evict.patch",
    "nouveau-own-room.patch",
    "nouveau-flush.patch",
    "nouveau-finished.patch",
    "nouveau-zcull.patch",
    "nouveau-ring.patch",
    "nouveau-falcon-dma.patch",
    "nouveau-explicit-flips.patch",
    "nouveau-window-lut.patch",
];
/// Goes with `FILES` only on a computer whose small RTX 50 card needs the newer firmware.
const NEWER_FIRMWARE: (&str, &[u8]) = patches!["gb206-r580.patch"][0];
pub const NEWER_FIRMWARE_PROFILE: &str = "gb206-r580";
/// What the GB205 profile applies on top of `FILES`.
const GB205_FILES: [(&str, &[u8]); 2] = patches!["gb206-r580.patch", "gb205-r580.patch"];
pub const GB205_PROFILE: &str = "gb205-r580";
const GB205_FIRMWARE: [&str; 3] = ["bootloader-580.196.11.bin", "fmc-580.196.11.bin", "gsp-580.196.11.bin"];
const NEEDED: [&str; 2] = ["drivers/gpu/drm/nouveau", "include/uapi/drm/nouveau_drm.h"];

pub const TRUSTED: &str = "/var/lib/pengvin/nouveau";

struct Source {
    version: (u32, u32),
    release: &'static str,
    sha256: &'static str,
    kept: &'static str,
}

const SOURCES: [Source; 3] = [
    Source { version: (7, 2), release: "7.2.15", sha256: "d0f6b1d7324c937ccaeb5c4ca7084bfcf71db2edb3e2d3a31f0ad83a681809ab", kept: "11c7f836a239e199af53b1e4493ec97f40ac2bd736eefffc0d2438f6bb6872ca" },
    Source { version: (7, 3), release: "7.3", sha256: "87363c24f10e06321eb362765521094e94471f6bff8bce2d6b3e40f39f004953", kept: "555c12a58bb12923ff7fe73fb2a97613f22ded53bfaa20646954cd611ef89ace" },
    Source { version: (7, 4), release: "7.4", sha256: "59e4a4492710120c2bbbb4308a230137d40e5c3addfda656ef443153f02c5db6", kept: "3a83fd41bedbfbc094c804af62546b985ddc9214b50fbdbef9850a741a4070a7" },
];

impl Source {
    fn of(kernel: &str) -> Option<&'static Self> {
        let mut parts = kernel.split('.');
        let major = parts.next()?.parse().ok()?;
        let minor: String = parts.next()?.chars().take_while(char::is_ascii_digit).collect();
        let version = (major, minor.parse().ok()?);
        SOURCES.iter().find(|source| source.version == version)
    }

    fn name(&self) -> String {
        format!("linux-{}", self.release)
    }

    fn download(&self) -> Download {
        let name = format!("{}.tar.xz", self.name());
        Download { url: format!("https://cdn.kernel.org/pub/linux/kernel/v{}.x/{name}", self.version.0), name, sha256: self.sha256 }
    }
}

pub fn root(settings: &Settings) -> PathBuf {
    settings.paths.deps.join("nouveau")
}

pub fn running() -> String {
    std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default().trim().to_owned()
}

/// The headers of `kernel`. Fedora links them by their full path, which a Distrobox has under `/run/host`.
fn headers(kernel: &str) -> PathBuf {
    let host = tool::host();
    let build = host.join("lib/modules").join(kernel).join("build");
    let linked = build.read_link().ok().and_then(|to| Some(host.join(to.strip_prefix("/").ok()?)));
    linked.unwrap_or(build)
}

/// Whether PengVIn's changes apply to the kernel this computer runs.
pub fn supported() -> bool {
    Source::of(&running()).is_some()
}

pub fn downloads() -> Vec<Download> {
    Source::of(&running()).map(Source::download).into_iter().collect()
}

fn has_gb205(gpus: &[Gpu]) -> bool {
    gpus.iter().any(|gpu| gpu.vendor == NVIDIA && gpu.device_id().is_some_and(|id| (0x2f00..=0x2f7f).contains(&id)))
}

/// Which cards the module is built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Profile {
    Standard,
    /// For a GB206 or GB207 that did not start on the firmware the standard module asks for.
    NewerFirmware,
    /// GB205 only starts on GSP firmware 580.196.11. Its patches include those of `NewerFirmware`.
    Gb205,
}

impl Profile {
    fn of(gb205: bool, newer_firmware: bool) -> Self {
        match (gb205, newer_firmware) {
            (true, _) => Self::Gb205,
            (false, true) => Self::NewerFirmware,
            (false, false) => Self::Standard,
        }
    }

    /// The profile as `build-nouveau.sh` names it, empty for the standard module.
    fn name(self) -> &'static str {
        match self {
            Self::Standard => "",
            Self::NewerFirmware => NEWER_FIRMWARE_PROFILE,
            Self::Gb205 => GB205_PROFILE,
        }
    }

    fn version(self) -> String {
        match self {
            Self::Standard => version(),
            Self::NewerFirmware => newer_firmware_version(),
            Self::Gb205 => gb205_version(),
        }
    }

    fn files(self) -> impl Iterator<Item = (&'static str, &'static [u8])> {
        let own: &'static [(&str, &[u8])] = match self {
            Self::Standard => &[],
            Self::NewerFirmware => &[NEWER_FIRMWARE],
            Self::Gb205 => &GB205_FILES,
        };
        FILES.into_iter().chain(own.iter().copied())
    }

    /// The firmware this profile needs that is in none of the folders the kernel looks in.
    fn missing_firmware(self, host: &Path, kernel: &str) -> Vec<&'static str> {
        let root = host.join("lib/firmware");
        let folders = [root.join("updates").join(kernel), root.join("updates"), root.join(kernel), root];
        let found = |name: &str| {
            folders.iter().any(|folder| {
                ["", ".zst", ".xz"].iter().any(|packed| folder.join("nvidia/gb205/gsp").join(format!("{name}{packed}")).is_file())
            })
        };
        match self {
            Self::Standard | Self::NewerFirmware => Vec::new(),
            Self::Gb205 => GB205_FIRMWARE.into_iter().filter(|name| !found(name)).collect(),
        }
    }
}

pub struct Module {
    root: PathBuf,
    kernel: String,
    pub firmware: Firmware,
    gb205: bool,
}

impl Module {
    pub fn of(settings: &Settings) -> Self {
        Self { root: root(settings), kernel: running(), firmware: Firmware::of(settings), gb205: has_gb205(&gpu::gpus()) }
    }

    fn folder(&self) -> PathBuf {
        self.root.join(&self.kernel)
    }

    fn stamp(&self) -> PathBuf {
        self.folder().join("patches")
    }

    fn needs(&self) -> Profile {
        Profile::of(self.gb205, self.firmware.wanted())
    }

    /// The profile `build-nouveau.sh` takes, empty for the standard module.
    pub fn profile(&self) -> &'static str {
        self.needs().name()
    }

    fn version(&self) -> String {
        self.needs().version()
    }

    pub fn trusted(&self) -> String {
        format!("{TRUSTED}/{}-{}.ko", self.kernel, self.version())
    }

    pub fn sources(&self) -> Result<Vec<u8>, String> {
        let source = Source::of(&self.kernel).ok_or(en("The Nouveau module builds on Linux 7.2, 7.3 and 7.4 only."))?;
        let root = self.root.join(source.name());
        let files = kept(&root).unwrap_or_default();
        if digest(files.iter().map(|(name, content)| (name.as_str(), content.as_slice()))) != source.kept {
            let _ = std::fs::remove_dir_all(&root);
            let _ = std::fs::remove_file(self.stamp());
            return Err(en("The kernel’s source on this PC was changed. Set up the preview again.").into());
        }
        let mut archive = tar::Builder::new(Vec::new());
        let patches = self.needs().files().map(|(name, content)| (format!("patches/{name}"), content));
        let linux = files.iter().map(|(name, content)| (format!("linux/{name}"), content.as_slice()));
        for (name, content) in patches.chain(linux) {
            let mut header = tar::Header::new_gnu();
            header.set_size(content.len() as u64);
            header.set_mode(0o644);
            archive.append_data(&mut header, name, content).map_err(|error| error.to_string())?;
        }
        archive.into_inner().map_err(|error| error.to_string())
    }

    pub fn present(&self) -> bool {
        self.stamp().is_file()
    }

    pub fn current(&self) -> bool {
        std::fs::read_to_string(self.stamp()).is_ok_and(|stamp| stamp == self.version()) && (!self.firmware.wanted() || self.firmware.present())
    }

    /// Whether the module was set up by another PengVIn, of other patches. One for the other firmware is not older.
    pub fn outdated(&self) -> bool {
        std::fs::read_to_string(self.stamp()).is_ok_and(|stamp| ![version(), newer_firmware_version(), gb205_version()].contains(&stamp))
    }

    pub fn plan(&self) -> String {
        if self.current() {
            return "current".into();
        }
        match Source::of(&self.kernel) {
            Some(source) => format!("would fetch the source of {} into {}. `pengvin driver nouveau --patched` builds it", source.name(), self.root.display()),
            None => format!("cannot build for Linux {}", self.kernel),
        }
    }

    pub fn build(&self, reporter: &Reporter) -> Result<(), Failure> {
        if self.current() {
            reporter.note(&format!("nouveau: current in {}", self.folder().display()));
            return Ok(());
        }
        let Some(source) = Source::of(&self.kernel) else {
            return Err(Failure::Requirement(en("The Nouveau module builds on Linux 7.2, 7.3 and 7.4 only.").into()));
        };
        let headers = headers(&self.kernel);
        let Ok(config) = std::fs::read_to_string(headers.join(".config")) else {
            if crate::run::nouveau::built_for("nouveau").is_none() {
                return Err(Failure::Requirement(
                    en("The running kernel’s modules are gone, as after a kernel update: restart the computer first.").into(),
                ));
            }
            return Err(Failure::Requirement(
                en("Install the headers of the kernel you are running (linux-headers or kernel-devel), then try again.").into(),
            ));
        };
        tool::require("nouveau", &HERE)?;
        tool::require_for_root("nouveau", &needs(&config))?;
        let missing = self.needs().missing_firmware(&tool::host(), &self.kernel);
        if !missing.is_empty() {
            return Err(Failure::Requirement(format!(
                "This card needs NVIDIA's GSP firmware 580.196.11. Put {} in /usr/lib/firmware/updates/nvidia/gb205/gsp, then try again.",
                missing.join(", ")
            )));
        }
        std::fs::create_dir_all(&self.root).at(self.root.display())?;
        self.forget_old_kernels();
        if self.firmware.wanted() {
            self.firmware.fetch(reporter)?;
        }
        let temp = tempfile::tempdir_in(&self.root).at(self.root.display())?;
        self.source(source, temp.path(), reporter)?;
        let folder = self.folder();
        super::remove_path(&folder)?;
        std::fs::create_dir_all(&folder).at(folder.display())?;
        std::fs::write(self.stamp(), self.version()).at(self.stamp().display())
    }

    /// The part of the kernel's source the module is made from: the archive is large, so only that is kept.
    fn source(&self, source: &Source, temp: &Path, reporter: &Reporter) -> Result<(), Failure> {
        let kept = self.root.join(source.name());
        if NEEDED.iter().all(|path| kept.join(path).exists()) {
            return Ok(());
        }
        super::remove_path(&kept)?;
        let file = source.download();
        let archive = temp.join(&file.name);
        reporter.installing(en("Downloading the kernel’s source…"));
        sdk::fetch(&file.url, file.sha256, &archive, reporter)?;
        let tree = temp.join(source.name());
        reporter.installing(en("Unpacking the kernel’s source…"));
        let mut unpack = Command::new("tar");
        unpack.arg("-xJf").arg(&archive).arg("-C").arg(temp).args(NEEDED.map(|path| format!("{}/{path}", source.name())));
        tool::shows(&mut unpack, reporter).map_err(Failure::Source)?;
        std::fs::remove_file(&archive).at(archive.display())?;
        std::fs::rename(&tree, &kept).at(kept.display())
    }

    fn forget_old_kernels(&self) {
        let installed = tool::host().join("lib/modules");
        let folders = std::fs::read_dir(&self.root).into_iter().flatten().flatten();
        for folder in folders.filter(|folder| folder.path().join("patches").is_file()) {
            if folder.file_name().to_str() != Some(&self.kernel) && !installed.join(folder.file_name()).is_dir() {
                let _ = std::fs::remove_dir_all(folder.path());
            }
        }
    }
}

/// The version `build-nouveau.sh` gives the standard module made of these files.
pub fn version() -> String {
    let patches = FILES.iter().filter(|(name, _)| *name != "build-nouveau.sh");
    let mut sums: Vec<_> = patches.map(|(_, content)| tool::sha256(content) + "\n").collect();
    sums.sort_unstable();
    tool::sha256(sums.concat().as_bytes())
}

/// The version it gives the module for the newer firmware.
pub fn newer_firmware_version() -> String {
    format!("{}-{NEWER_FIRMWARE_PROFILE}-{}", version(), tool::sha256(NEWER_FIRMWARE.1))
}

/// The version it gives the module for a GB205 card.
pub fn gb205_version() -> String {
    format!("{}-{GB205_PROFILE}-{}", version(), tool::sha256(&GB205_FILES.map(|(_, content)| content).concat()))
}

fn kept(root: &Path) -> std::io::Result<Vec<(String, Vec<u8>)>> {
    let mut files = Vec::new();
    for entry in NEEDED.iter().flat_map(|path| WalkDir::new(root.join(path)).sort_by_file_name()) {
        let entry = entry?;
        if entry.file_type().is_file() {
            let name = entry.path().strip_prefix(root).unwrap_or(entry.path()).to_string_lossy().into_owned();
            files.push((name, std::fs::read(entry.path())?));
        }
    }
    Ok(files)
}

fn digest<'a>(files: impl IntoIterator<Item = (&'a str, &'a [u8])>) -> String {
    let mut hash = Sha256::new();
    for (name, content) in files {
        hash.update(name.as_bytes());
        hash.update((content.len() as u64).to_le_bytes());
        hash.update(content);
    }
    hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect()
}

const HERE: [Need; 3] = [tool("curl", "curl", "curl", "curl"), tool("tar", "tar", "tar", "tar"), tool("xz", "xz", "xz", "xz-utils")];

fn needs(config: &str) -> Vec<Need> {
    let mut needs = vec![
        tool("bash", "bash", "bash", "bash"),
        tool("git", "git", "git", "git"),
        tool("make", "make", "make", "make"),
        tool("tar", "tar", "tar", "tar"),
        tool("modinfo", "kmod", "kmod", "kmod"),
    ];
    if config.lines().any(|line| line == "CONFIG_CC_IS_CLANG=y") {
        needs.extend([
            tool("clang", "clang", "clang", "clang"),
            tool("ld.lld", "lld", "lld", "lld"),
            tool("llvm-strip", "llvm", "llvm", "llvm"),
        ]);
    } else {
        needs.extend([tool("gcc", "gcc", "gcc", "gcc"), tool("strip", "binutils", "binutils", "binutils")]);
    }
    needs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(vendor: u32, device: &str) -> Gpu {
        Gpu { sysfs: PathBuf::new(), vendor, device: device.into(), revision: String::new(), boot: false, memory: 0 }
    }

    #[test]
    fn only_a_gb205_card_takes_the_gb205_patches() {
        let intel = card(gpu::INTEL, "0x7d67");
        assert!(has_gb205(&[intel.clone(), card(NVIDIA, "0x2f58")]));
        assert!(has_gb205(&[card(NVIDIA, "0x2f04")]));
        for other in ["0x2d04", "0x2c05", "0x2704", "0x2e12"] {
            assert!(!has_gb205(&[intel.clone(), card(NVIDIA, other)]), "{other}");
        }
        assert!(!has_gb205(&[card(gpu::AMD, "0x2f58")]));
        assert_eq!(Profile::of(false, false), Profile::Standard);
        assert_eq!(Profile::of(false, true), Profile::NewerFirmware);
        assert_eq!(Profile::of(true, false), Profile::Gb205);
        assert_eq!(Profile::of(true, true), Profile::Gb205);
        assert_eq!(Profile::Standard.files().count(), FILES.len());
        assert!(Profile::Gb205.version().starts_with(&format!("{}-gb205-r580-", version())));
    }

    #[test]
    fn gb205_firmware_is_found_where_the_kernel_looks() {
        let host = tempfile::tempdir().unwrap();
        assert_eq!(Profile::Gb205.missing_firmware(host.path(), "7.3.10"), GB205_FIRMWARE);
        assert!(Profile::Standard.missing_firmware(host.path(), "7.3.10").is_empty());
        for (folder, name) in [("updates", "bootloader-580.196.11.bin"), ("", "fmc-580.196.11.bin.zst")] {
            let folder = host.path().join("lib/firmware").join(folder).join("nvidia/gb205/gsp");
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join(name), b"").unwrap();
        }
        assert_eq!(Profile::Gb205.missing_firmware(host.path(), "7.3.10"), ["gsp-580.196.11.bin"]);
    }
}
