# Spreading Tourists over Amsterdam to Reduce Crowdedness

## 🌟 Introduction

Amsterdam is a popular destination for tourists, which can lead to heavy crowdedness in specific areas of the city.
This project is a collaboration between **Amsterdam and Partners (A&P)** and the **Analytics and Optimization group at VU Amsterdam**.

By leveraging historical transaction data from approximately 1.9 million Amsterdam City Card visits between 2022 and 2024, 
we aim to better understand tourist flow and optimize the visitor experience by developing a recommendation system with
which tourists can be steered towards slightly less busy locations (museums, bars, canal cruises, etc.).

## 🎯 Project Goals

The primary objectives of this project are:

* **Recommendation System:** Develop an algorithm to steer tourists toward less busy, yet still enjoyable, locations (museums, bars, canal cruises).
* **Balancing Parameters:** Optimize recommendations based on **Novelty** (unpopular spots), **Diversity**, **Time-slots**, **Weather**, **District Pressure**, and **Distance**.
* **Decision Support Dashboard:** Create an interactive dashboard (using **Streamlit**) for A&P managers to visualize current district "busyness" and track "typical tourist" behavior.

---

## 🚀 Installation & Setup

This project uses [uv](https://github.com/astral-sh/uv), an Python package management and environment syncing.

### 1. Install uv

**On Windows (PowerShell/Command Prompt):**

```powershell
winget install astral-sh.uv

```

**On macOS (Terminal):**

```bash
brew install uv

```

**Alternatively, via pip:**

```bash
pip install uv

```

### 1.5 Fallback

In case of failure:

1. Firstly, clone the repo and go in that directory (Step 2) .
2. Create a virtual environment. Below, creates a venv in the current directory.
```bash
python -m venv path venv
````
3. Activate the environment.

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/MacOS:**
```bash
source ./venv/bin/activate
```
4. Use the **requirements.txt** to install python package with pip.
```bash
pip install -r requirements.txt
```
5. Proceed unto Step 5 to obtain keys.

>
> **Note:** In section _Usage_, run the alternative command of streamlit
>
>

### 2. Clone the Repository

Clone this project using Git:

```bash
git clone https://github.com/NitinC09/Project-OBP.git
cd Project-OBP

```

### 3. Sync the Environment

Run the sync command. This will automatically create a virtual environment (`.venv`) and install all necessary dependencies as defined in the lockfile:

```bash
uv sync

```

### 4. Configure Your Editor

To ensure your editor uses uv's Python version and packages:

* **VS Code / VSCodium:**
1. Open the Command Palette (`Ctrl+Shift+P` or `Cmd+Shift+P`).
2. Type **"Python: Select Interpreter"**.
3. Choose the interpreter located inside your project folder: `./venv/bin/python` (Windows/macOS/Linux).

* **PyCharm:**
1. Go to **Settings** > **Project** > **Python Interpreter**.
2. Click **Add Interpreter** > **Local Interpreter**.
3. Select **Virtualenv Environment** and point it to the `.venv` folder in your project root.

### 5. Obtain API Keys

To obtain the necessary keys:

* **KNMI:**
1. Go to: [KNMI](https://developer.dataplatform.knmi.nl/open-data-api#token).
2. In the top bar, click on **Register**. Make an account and login.
3. In the top bar, click on **API Catalog**.
4. Under Open Data API, click on green bar **Request an API Key**.

* **Google:**
1. Go to: [Google Cloud](https://console.cloud.google.com/apis/dashboard).
2. On the left-hand side under _API & Service_, go to **Credentials**.

_In case you do not have a project. Make a project and name it, it can be anything._

3. In Credentials, click on the **+ Create credentials**, then click on API key. Give the API key a name and for now, do not restrict the API or Applications.
4.  After creating the API key, go to _API & Service → Library_. In Library, search for these API which we will be enabling: _**Places API**_, _**Routes API**_, _**Directions API**_. After enabling them, wait for about 1-2 min for the service to turn them on.

_Only once, google might ask you to verify by providing your visa/credit card, which you will be placed in a “Free tier”. You will not be automatically upgraded, and you will not be charged once your free requests are maxed out, only when you upgrade to the paid version, you will be charged._

6. If you are finished, you can delete the API key if you desire. Anytime, you can create a new API, but you need to walk steps 3 and 4 again.

7. Store both keys in separate text files (.txt) (e.g. _knmi-key.txt_ and _google-key.txt_)

### 6. Load API Keys

To ensure the dashboard is loaded correctly, firstly, load the keys in the **algorithm_service.py** file:

* **KNMI:**
1. Copy the file path of your knmi key text file (e.g. /path/to/knmi-key.txt (Linux/MacOS), \C:\path\to\knmi-key.txt (Windows))
2. In **algorithm_service.py** under class _KeyManager_, put the path as a string in the key_paths
```
key_paths = [
"/path/to/knmi-key.txt"
]  # User's personal KNMI API key
```

* **Google:**
1. Copy the file path of your google key text file (e.g. /path/to/google-key.txt (Linux/MacOS), \C:\path\to\google-key.txt (Windows))
2. In **algorithm_service.py** under class _KeyManager_, put the path as a string in the google_key_paths
```
google_key_paths = [
"/path/to/google-key.txt"
]  # User's personal Google API key
```

The **api_instructions.docx** contains a picture guide, which should make it more easier to follow.

>
> **Note:** For security, do not upload any API keys.
>
>

---

## 📊 Data Overview

The project utilizes City Card transactional data with the following key attributes:

* **CCID_Upper:** Unique identifier for each card.

* **Locatie:** The specific location visited.

* **Stadsdeel:** Region within the Amsterdam Metropolitan Area where the location is situated.

* **Datum:** Date and time of the transaction.

* **Kaartduur:** Validity duration of the card used (hours).

* **Card Type:** Digital Card (1) or Physical Card (0).

> 
> **Note:** The dataset accounts for external factors such as the post-COVID-19 recovery in 2022 and shifting partner locations like the Van Gogh Museum or Lookout.
> 
> 

---

## 🛠 Usage

To launch the dashboard and view the recommendation engine:

```bash
uv run streamlit run app.py

```

Alternative (_Fallback if uv is not working_),
```bash
streamlit run app.py

```

---

## 📜 License

This project is licensed under the [GPL-3.0 License](https://www.gnu.org/licenses/gpl-3.0.en.html).





---

## Credits

Originally built for the Project Optimization of Business Processes course at VU Amsterdam by E. Haan, N. Chote, S. Azakri, S. Bhatt and J. van der Plas, supervised by Berend Markhorst. This is a private working copy of the team repo. The City Card data and API keys are deliberately not tracked here.
