# ACTION: Towards Test-Time Adaptation for Video Anomaly Detection

## 📌 Overview
ACTION is a test-time adaptation framework for Video Anomaly Detection (VAD). It addresses distribution shifts in real-world videos (lighting, viewpoint changes, scene dynamics) while preventing corruption from unlabeled anomalies during adaptation.

---

## 🚀 Key Idea
Traditional VAD models struggle under domain shift. ACTION introduces:

- 🔍 **Anomaly-aware confidence filtering**
- ⏱️ **Multi-scale temporal consistency**
- 🧠 **Scene-adaptive memory module**

These components allow stable adaptation without retraining or source data access.

---

## 📷 Figures

### Framework Overview
 
<img width="3212" height="1404" alt="Main_f" src="https://github.com/user-attachments/assets/209cbfeb-bd54-4676-b2c3-e9f6c3a895b9" />


 
# ACTION: Test-Time Video Anomaly Detection

## 📌 Overview
This project implements **ACTION**, a test-time adaptation framework for Video Anomaly Detection (VAD).  
It handles real-world distribution shifts (lighting, viewpoint, scene changes) using anomaly-aware adaptation and temporal consistency.

---

# ACTION: Anomaly-Aware Test-Time Adaptation

Test-time adaptation for video anomaly detection on UCF-Crime (UCF),
ShanghaiTech (ST) and XD-Violence (XD), using pre-extracted I3D features.

## 📁 Project Files

 

| File | Description |
|---|---|
| `action.py` | The method: AnomalyGate, TemporalAnchor, Scene-Adaptive Normal Memory |
| `config.py` | Data paths and parameters |
| `data_loader.py` | Loader for UCF, ST and XD |
| `run_dataset.py` | Training and test-time adaptation on one dataset |
| `run_cross.py` | Cross-dataset evaluation (6 transfer settings) |
| `anomaly_gate.py` | Frame score, threshold and step size |
| `temporal_anchor.py` | Three temporal losses |
| `normal_memory.py` | Normal and anomaly memory |
| `run_anotta.py` | training and testing |
| `dataset1.py`, `dataset_xd.py` | UCF and XD feature loaders for initial one |

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

Set the data paths in `config.py` (ST, XD) and `dataset1.py` (UCF).

## 🚀 Run

```bash
python run_dataset.py --data ucf    # or: sht, xd, all
python run_cross.py --exp all       # or: ucf2sht, sht2ucf, ucf2xd, xd2ucf, sht2xd, xd2sht
```

## 🔧 Settings

Adam optimizer, learning rate 1e-4, batch size 32, 50 epochs.
The I3D backbone stays fixed during test-time adaptation.
All experimental configurations and hyperparameters are
provided in `config.py` and follow the settings reported
in the paper.

## 🧪 More Experiments

More experiments are in the
[Extra_experiment](https://github.com/khansobuz/ACTION/tree/main/Extra_experiment) folder.


## 🔁 Cross-Dataset Evaluation

Evaluates performance under domain shift across datasets:

| Method | UCF→ST | ST→UCF | UCF→XD | XD→UCF | ST→XD | XD→ST |
|--------|--------|--------|--------|--------|--------|--------|

Implemented in:
## 📊 Datasets
- UCF-Crime
- XD-Violence
- ShanghaiTech
- Cross-dataset evaluation
# ACTION: Test-Time Video Anomaly Detection


## 🌐 Dataset Links

- 🔗 UCF-Crime  
https://openaccess.thecvf.com/content_cvpr_2018/html/Sultani_Real-World_Anomaly_Detection_CVPR_2018_paper.html  

- 🔗 XD-Violence  
https://link.springer.com/chapter/10.1007/978-3-030-58577-8_20  

- 🔗 ShanghaiTech  
https://openaccess.thecvf.com/content_cvpr_2018/html/Liu_Future_Frame_Prediction_CVPR_2018_paper.html  


---

## ⚙️ Installation
```bash
git clone https://github.com/khansobuz/ACTION.git
cd ACTION
pip install -r requirements.txt


## 📧 Contact

For questions, technical support, or further information about the implementation, please contact:

**Md Sabuj Khan**  
Email: khansobuz203@gmail.com
