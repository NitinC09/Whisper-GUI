# Whisper GUI Documentation

This program provides a **graphical user interface (GUI)** for running the **OpenAI Whisper transcription tool**. It is built with Flet and runs on Linux, Windows and macOS, and can also be opened in a browser. 
It handles command construction, execution, and real-time log output, allowing you to easily configure transcription tasks without using the command line.

![Whisper GUI: the Model page](docs/screenshot.png)

---

## Installation

Follow these steps to set up your environment and install the required packages.

### Prerequisites

Before starting, ensure you have the following installed on your system:

* **Python 3.13+**: Available from [python.org](https://www.python.org/). If you use uv (see below), it installs the right version for you.
* **FFmpeg**: This is **mandatory** for Whisper to handle audio and video files.
    * **macOS (Homebrew):** `brew install ffmpeg`
    * **Linux (Arch):** `sudo pacman -S ffmpeg`
    * **Windows:** Download the binaries or use a package manager like Chocolatey (`choco install ffmpeg`). Ensure the executable is correctly configured in your system's **PATH**.

### Install uv

The project is managed with [uv](https://docs.astral.sh/uv/getting-started/installation/), which creates the virtual environment and installs the right Python automatically.

### Clone the Repository

Git
```bash
git clone https://github.com/NitinC09/Whisper-GUI.git
```

Alternatively, download the zip file.

### Install Dependencies

Nothing to do here: the first start in step 4 installs everything pinned in `uv.lock`, with a progress window. To install it beforehand instead, run `uv sync` in the cloned folder.

To add or remove a package later, use `uv add <package>` or `uv remove <package>`.

**Note on PyTorch (GPU Support):** The default dependencies include PyTorch (`torch`). Intel GPUs (xpu) are supported through PyTorch's built-in XPU backend.
If you have an NVIDIA or AMD GPU, you must install CUDA toolkit before installing openai-whisper. Consult the official [PyTorch](https://pytorch.org/get-started/locally/) or [Nvidia](https://docs.nvidia.com/cuda/cuda-quick-start-guide/index.html) website for the specific CUDA installation command for your system.

### 4. Run the Program

Execute the main script:
```bash
uv run whisper_GUI.py
```

The first start installs the packages, several GB with PyTorch, so it takes a while. The program does this itself: it first installs only Flet (the toolkit the app itself uses), which draws a "Setting up" window with the progress, then installs the rest. Flet's desktop client (about 46 MB) is downloaded once on the first start. Without a display, with `--web` or if the window cannot open, the progress is printed in the terminal instead. Closing the window cancels the setup, and the next start continues it. After an update that changes the packages the window appears again, and when nothing is missing the program starts right away.
Packages you added yourself, such as `faster-whisper`, stay installed. To skip the check, set `WHISPER_GUI_NO_SETUP=1`. Running `uv sync` yourself first also works, but then `uv` installs without the window.

To use faster-whisper as an engine, install the optional package:
```bash
uv sync --extra faster
```

To open the program in a browser, for example on a phone, start it with `--web`. It is served on `127.0.0.1:8550`. Add `--host` to make it reachable from other devices.
The transcribing still runs on the computer, not on the phone.

When served to other devices, the page asks for an access token. It is shown in the terminal when the program starts, or you can set it yourself with the `WHISPER_GUI_TOKEN` environment variable.
Visitors cannot choose programs or extra arguments, cannot change the server addresses (so your keys only go to the servers you set) and are not offered the keyring, and their changes are not saved. The page is plain HTTP, so only do this on a network you trust.

If you only use one environment, you can create a .desktop file to launch the application.

Create and save this example desktop file (whisper.desktop) in the PATH: `~/.local/share/applications`.
```bash
[Desktop Entry]
Name=Whisper (GUI)
Type=Application
Path=/path/to/Whisper-GUI
Exec=uv run whisper_GUI.py
Icon=com.super_productivity.SuperProductivity
Terminal=false
Categories=Audio
X-AppImage-Integrate=false
```
Change the `Exec` line according to your situation.

If the icon is not showing up, change `Icon` to a compatible one of your choice.

## Usage

### Configure the Task

The sections are in the sidebar on the left. Use the button at the top to open or close it, and the `Simple` or `Advanced` switch to show fewer or more options.
On the first start (no settings file), the task is translate with Whisper (built-in), the medium model, on the cpu.

* **_Input_**: Click Browse to select the audio or video file.

* **_Model_**: Choose the task and what to transcribe with: `Whisper`, `faster-whisper`, `whisper.cpp` or a `Server` with an OpenAI-style audio API. The language, device and model options change with your choice.

  For Whisper, `Official` lists the Whisper models and `Local files` lists your own .pt files. Use `Add model file` for a file outside the model folder.

  When the task is translate, `Translate with` is also shown here. Choose `Whisper` (to English only) or LM Studio, Ollama or Claude. Whisper transcribes first and the model then translates the files into the language you choose.

* **_Export_**: Specify the output folder. If left blank, the files will be saved next to the input file.
  (**WARNING!**) Files with the same name in the output folder are overwritten. Either change the name of the input or the output file.

* **_Advanced_**: Only the options that your engine and device use are shown.

* **_Settings_**: Set the Whisper executable and choose the `Built-in` or `System` file dialog. If the system dialog fails, the built-in one is used.

Your choices are saved to `~/.config/whisper-gui/settings.ini`.

Consult [whisper](https://github.com/openai/whisper) github or use the `whisper --help` cli command for all supported features.

### Start and Stop

Click the `Execute` button to start. The `Output` bar at the bottom opens the log and the progress. Use `Stop` to terminate the running process, and `Clear` to empty the log.

### API Keys

API keys are never written to the settings file. Paste the key in the program (it stays in memory), or set it in your shell before starting:

* **_Server_**: `WHISPER_GUI_SERVER_KEY`
* **_LLM (LM Studio, Ollama)_**: `WHISPER_GUI_LLM_KEY`
* **_Claude_**: `ANTHROPIC_API_KEY`, only used for `https://api.anthropic.com`. `OPENAI_API_KEY` is likewise only used for `https://api.openai.com`, so a key is never sent to another server.

To keep a key between sessions, install the optional keyring support with `uv sync --extra keyring` (add `--extra faster` if you use faster-whisper, as `uv sync` removes extras that are not named). A `Remember in the system keyring` switch then appears under the key field. The key is kept by your desktop's keyring (Secret Service, Keychain or Credential Manager), for that server only.

A key about to be sent over plain `http` to another machine shows a warning, since others on the network could read it. Prefer an `https` address.

A password or token inside a server address (`user:pass@` or after a `?`) is not saved either, so an address that needs a `?` option has to be entered again after a restart.

For detailed installation steps for the PyTorch framework, especially with GPU support (CUDA, ROCm), please refer directly to the official [PyTorch installation page](https://pytorch.org/get-started/locally/).
Utilizing CUDA or other accelerated devices significantly speeds up transcription.

## Development

### Keeping keys out of the repository

The repository never contains API keys. `scripts/check_secrets.py` checks for them, and a GitHub workflow runs it on every pull request. To run it before every commit, enable the hook once:
```bash
git config core.hooksPath .githooks
```

### Layout

`whisper_GUI.py` is the only Python file in the project folder: the script header for `uv`, the call to the bootstrap, the access-token screen and `main()`. Everything else lives in the `whisper_ui` package (tests in `tests/`, helper scripts in `scripts/`):

| Module | What it holds |
|---|---|
| `theme.py`, `tables.py` | Colours and spacing; the fixed lists and texts (engines, formats, hover tips, sections). Data only. |
| `engines.py` | What the machine and the installed Whisper offer: languages, models, devices, programs. No UI. |
| `config.py`, `process.py` | Settings and the command line per engine; the worker that runs a program and the log. No UI. |
| `bootstrap.py` | First-start setup window and dependency install. Standard library only until Flet is installed. |
| `apikeys.py`, `llm_translate.py`, `whisper_info.py`, `filebrowser.py`, `fileportal.py` | Key lookup, LLM translation, Whisper's tables read without importing it, the file browser, the portal file picker. |
| `transcribe_runner.py` | Run by path as a child process for the faster-whisper, whisper.cpp and server engines. |
| `app.py` | The `App` class, put together from the mixins below. |
| `shell.py`, `widgets.py`, `dialogs.py` | The frame (sidebar, dock, navigation), shared widgets, messages and file pickers. |
| `view_*.py` | One page each: input, model, export, advanced, settings. |
| `run.py` | Starting, watching and stopping a run, and what happens to its output. |

Only `whisper_ui.bootstrap` may be imported before `bootstrap.ensure()` has run (the rest needs Flet, and `whisper_ui/__init__.py` imports nothing); a test checks this.

### Tests

```bash
uv run python -m unittest discover -s tests
```

## Credits

This program is only an interface. The speech recognition and translation are done by [Whisper](https://github.com/openai/whisper), created by OpenAI and released under the MIT License. See the paper [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) by Radford et al.

## License

This project is licensed under the **GNU General Public License v3.0** ([LICENSE](LICENSE)).
