# Whisper GUI Documentation

This program provides a **graphical user interface (GUI)** built with PySide6 for running the **OpenAI Whisper transcription tool**. 
It handles command construction, execution, and real-time log output, allowing you to easily configure transcription tasks without using the command line.

---

## Installation

Follow these steps to set up your environment and install the required packages.

### Prerequisites

Before starting, ensure you have the following installed on your system:

* **Python 3.8+**: Available from [python.org](https://www.python.org/).
* **FFmpeg**: This is **mandatory** for Whisper to handle audio and video files.
    * **macOS (Homebrew):** `brew install ffmpeg`
    * **Linux (Arch):** `sudo pacman -S ffmpeg`
    * **Windows:** Download the binaries or use a package manager like Chocolatey (`choco install ffmpeg`). Ensure the executable is correctly configured in your system's **PATH**.

### Create and Activate a Virtual Environment

It is highly recommended to use a virtual environment to isolate the project's dependencies.

Create the virtual environment in a directory named '.venv'
```bash
python3 -m venv .venv
```
Activate the environment

On macOS/Linux:
```bash
source .venv/bin/activate
```
On Windows (Command Prompt/PowerShell):
```bash
.\.venv\Scripts\activate
```

### Clone the Repository

Git
```bash
git clone https://github.com/NitinC09/Whisper-GUI.git
```

Alternatively, download the zip file.

### Install Dependencies

For this application to run, you need the Python script (`whisper-GUI.py`), and the `requirements.txt`.

Install the required packages listed in requirements.txt
```bash
pip install -r requirements.txt
```

**Note on PyTorch (GPU Support):** The standard `requirements.txt` installs PyTorch by default (i.e., pip install torch) and Intel ARC support (i.e. pip install intel_extension_for_pytorch). 
If you have an NVIDIA or AMD GPU, you must install CUDA toolkit before installing openai-whisper. Consult the official [PyTorch](https://pytorch.org/get-started/locally/) or [Nvidia](https://docs.nvidia.com/cuda/cuda-quick-start-guide/index.html) website for the specific CUDA installation command for your system.

### 4. Run the Program

With the virtual environment active, execute the main script:
```bash
python whisper-GUI.py
```

If you only use one environment, you can create a .desktop file to launch the application.

Create and save this example desktop file (whisper.desktop) in the PATH: `~/.local/share/applications`.
```bash
[Desktop Entry]
Name=Whisper (GUI)
Type=Application
Exec=/home/$USER/.local/share/.venv/bin/python .local/bin/whisper-GUI.py
Icon=com.super_productivity.SuperProductivity
Terminal=false
Categories=Audio
X-AppImage-Integrate=false
```
Change the `Exec` line according to your situation.

If the icon is not showing up, change `Icon` to a compatible one of your choice.

## Usage

### Configure the Task

Once the application launches, use the `Transcription Options` tab to set up your task:

* **_Input File_**: Click Browse to select the audio or video file you want to transcribe.

* **_Model_**: Select a Whisper model (e.g., base, medium, large-v3). Smaller models are faster but less accurate.

* **_Task_**: Choose between transcribe (default) or translate (transcribe audio to English).

* **_Language_**: Enter the language of the audio (e.g., fr for French or ja for Japanese). Leave as auto to let Whisper detect it.

* **_Device_**: Select your preferred device (cpu, cuda, xpu, mps for Apple Silicon).

* **_Output Formats_**: Select the desired output file formats (.txt, .srt, .vtt, etc.).

* **_Output Directory_**: Specify an output folder (-o). If left blank, the files will be saved in the current working directory.

* **_Options (Flags)/Extra CLI Args_**: Adjust parameters like Verbose output (by default True, recommended for viewing progress) and Word-level timestamps.

* (**WARNING!**) **_Overwrite existing output files_**: By default, if the name of the input file is the same as one of your files in the output directory, the program will overwrite it.
  Either change the name of the input or output file.

Consult [whisper](https://github.com/openai/whisper) github or use the `whisper --help` cli command for all supported features.

### Start and Monitor

1. Click the `Execute` button to start the process.

2. The application will automatically switch to the `Output Log` tab.

3. The logs will display the full command executed and the real-time output from the Whisper CLI.

For advanced users, the `Show Full Command` option displays the completed CLI command. It can be used to double check or debug if you have selected the right options before executing.

### Stop or Clear

* **_Stop Process_**: Click the `Stop` button to immediately terminate the running transcription command.

* **_Clear Log_**: Use the `Clear Log` button to empty the current output history.

For detailed installation steps for the PyTorch framework, especially with GPU support (CUDA, ROCm), please refer directly to the official [PyTorch installation page](https://pytorch.org/get-started/locally/).
Utilizing CUDA or other accelerated devices significantly speeds up transcription.
