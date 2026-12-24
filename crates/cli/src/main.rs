//! Tesla dashcam clips to a 3D scene on this computer.
mod cache;
#[cfg(windows)]
mod gui;
mod publish;
mod run;
mod serve;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "dashsplat", version, about)]
struct Cli {
    /// Installation folder: ai, viewer, rig, drives, scenes [default: found from the program's own folder]
    #[arg(long, global = true, env = "DASHSPLAT_HOME")]
    home: Option<PathBuf>,
    /// Without a command the window opens
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Reconstruct a drive. Run it again to continue after an interruption
    Run(RunArgs),
    /// Show the finished scenes in the browser
    Serve {
        #[arg(long, default_value_t = 8090)]
        port: u16,
        /// Do not open the browser
        #[arg(long)]
        no_open: bool,
    },
    /// List the drives and what is done
    Status,
    /// Open the window: choose footage and options, follow the work, look at the results
    Gui,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
pub enum Quality {
    /// Road, vehicles and route only
    Preview,
    /// Buildings and trees, and the chase video
    Full,
}

#[derive(Args)]
pub struct RunArgs {
    /// Folder with the dashcam clips of one drive, such as a folder in TeslaCam/SavedClips
    footage: PathBuf,
    /// Name of the scene [default: the folder's name]
    #[arg(long)]
    name: Option<String>,
    #[arg(long, value_enum, default_value = "full")]
    quality: Quality,
    /// Part of the drive to use, in seconds from its start
    #[arg(long, num_args = 2, value_names = ["FROM", "TO"])]
    window: Option<Vec<f64>>,
    /// Chase video: all, none, or a part in seconds
    #[arg(long, num_args = 1..=2, default_values = ["all"], value_names = ["FROM", "TO"])]
    clip: Vec<String>,
    /// Do this stage and everything after it again
    #[arg(long, value_parser = clap::builder::PossibleValuesParser::new(run::STAGES))]
    from: Option<String>,
    /// Calibrate the cameras again from this drive, for example after a windscreen replacement
    #[arg(long)]
    recalibrate: bool,
    /// Decode the video on the processor instead of the graphics card
    #[arg(long)]
    no_cuda: bool,
    #[arg(long, env = "DASHSPLAT_FFMPEG", default_value = "ffmpeg")]
    ffmpeg: PathBuf,
}

/// The nearest folder above the program that holds the AI worker.
fn home() -> Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let here = std::env::current_dir()?;
    exe.ancestors()
        .chain(here.ancestors())
        .find(|p| p.join("ai/worker.py").is_file())
        .map(PathBuf::from)
        .context("the installation folder was not found; give it with --home")
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let home = std::path::absolute(cli.home.map_or_else(home, Ok)?)?;
    match cli.command {
        Some(Command::Run(a)) => run::run(&home, a),
        Some(Command::Serve { port, no_open }) => serve::serve(&home, port, !no_open),
        Some(Command::Status) => run::status(&home),
        #[cfg(windows)]
        None | Some(Command::Gui) => gui::open(home),
        #[cfg(not(windows))]
        None | Some(Command::Gui) => anyhow::bail!("the window needs Windows; see --help for the commands"),
    }
}
