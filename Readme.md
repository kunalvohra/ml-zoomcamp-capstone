# Vehicle Damage Classification for Insurance Claims

## Project Overview

This project implements an **deep learning solution** for **vehicle damage classification**, designed specifically for **insurance claims processing**.

The system analyzes uploaded vehicle images and classifies them into damage categories. This enables insurers to:

- Automate claim triage  
- Reduce manual adjuster workload  
- Accelerate claim settlement  
- Maintain auditability and governance  

The solution is built using **transfer learning**, **systematic hyperparameter tuning**, and **model checkpointing** to ensure the **best-performing model is selected in a reproducible and explainable manner**.

---

## Business Problem

Insurance companies process a large volume of vehicle claim images every day. Manual inspection is:

- Time-consuming  
- Costly  
- Inconsistent  
- Difficult to scale  

This project addresses the problem by providing an **automated image-based decision system** that determines whether a vehicle is damaged and the severity of the damage.

---

## Dataset Description

### Dataset Used (Public Proxy)

**Car Damage Detection Dataset (Kaggle)**  
https://www.kaggle.com/datasets/anujms/car-damage-detection



### Dataset Classes

The dataset is organized into the following classes:

| Class Name | Description |
|-----------|-------------|
| `whole` | Vehicle with no visible damage (whole vehicle) |
| `damage` | Dents, scratches, or small impact damage |

### Directory Structure

claims_data/
├── train/
│ ├── damage/
│ ├── whole/
│ 
├── val/
│ ├── damage/
│ ├── whole/


---

## Model Architecture

- **Framework**: TensorFlow / Keras  
- **Base Model**: ResNet50 (pre-trained on ImageNet)  
- **Approach**: Transfer Learning  

### Architecture Components

1. Pre-trained ResNet50 backbone (frozen initially)  
2. Global Average Pooling  
3. Fully Connected Dense Layer (ReLU)  
4. Dropout (regularization)  
5. Softmax output layer (3 classes)  

This architecture balances **accuracy**, **training efficiency**, and **generalization**.

---

## Techniques Used

### 1. Transfer Learning
- Uses ImageNet-trained ResNet50
- Reduces training time and data requirements
- Improves performance on limited datasets

### 2. Data Augmentation
Applied only to training data:
- Random horizontal flip  
- Random rotation  
- Random zoom  

This improves robustness to real-world image variability.

### 3. Sequential Hyperparameter Tuning
To minimize GPU utilization and improve auditability, hyperparameters were tuned **sequentially**, not in nested loops.

#### Phase 1 – Learning Rate Tuning
- Tested: `0.01`,`0.001`, `0.0001`
- Dropout fixed at `0.5`
- Selected based on validation accuracy and convergence stability

#### Phase 2 – Dropout Tuning
- Tested: `0.3`, `0.5`, `0.6`
- Learning rate fixed to the best value from Phase 1
- Selected based on generalization performance

### 4. Model Checkpointing
- Best model saved automatically using `ModelCheckpoint`
- Monitoring metric: validation accuracy

### 5. Early Stopping
- Prevents overfitting
- Stops training when validation loss stops improving

---

## How the Best Model Was Selected

The final model was selected based on:

1. Highest validation accuracy  
2. Stable training and validation loss curves  
3. Minimal overfitting  
4. Automatic checkpointing of the best epoch  
5. Final evaluation on a held-out test dataset  

This ensures full reproducibility and prevents test data leakage.

---

## Business Decision Logic

| Model Prediction | Business Action |
|-----------------|-----------------|
| No Damage | Auto-reject claim |
| Damage | Fast-track settlement with manual validation |

---

## API Usage

### Endpoint

POST /predict

### Request Type
- `multipart/form-data`

### Example Request (Python)

```python
import requests

url = "http://localhost:9696/predict"
files = {"file": open("vehicle.jpg", "rb")}

response = requests.post(url, files=files)
print(response.json())
Example Request (curl)
bash
Copy code
curl -X POST http://localhost:9696/predict \
     -F "file=@vehicle.jpg"
```

#### Sample API Response
```json
{
  "product_subscription_probability": 0.87,
  "product_subscription": true
}
```


Running the Project
- Install Dependencies

``` bash
pip install tensorflow flask pillow numpy matplotlib
```
or 
```bash
pip -r requirements.txt
```

- Prepare the Dataset

Ensure the dataset is placed under claims_data/ following the documented structure.

Train the Model
``` bash
python train.py
```

Start the API Server
``` bash
python predict.py
```

Run in a new terminal , to do classification using model.

```bash
python predict.py --image vehicle_example.jpg
```