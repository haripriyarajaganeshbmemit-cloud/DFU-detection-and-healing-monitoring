"""
Clinical Severity Classifier inference helper.

Loads a 4-class model trained on the DFUC2021 dataset (control / infection /
ischaemia / both) and maps its prediction to a severity label.

NOTE (mention this in your report): DFUC2021 requires requesting access via
the official challenge site -- it is not a simple one-click public download
like the DFUC2020 dataset used for the main ulcer/normal detection model.
Train this model with `DFU_Severity_Clinical_Training.ipynb` once you have
access.

The severity mapping below is a reasonable clinical synthesis (ulcers with
both infection AND ischaemia present are associated with the highest risk of
complications in DFU literature), not an official numeric staging scale such
as Wagner or WIfI -- state this clearly in your report.
"""

import numpy as np

CLINICAL_CLASSES = ["both", "control", "infection", "ischaemia"]  # alphabetical order

SEVERITY_MAP = {
    "control": "Mild (no infection or ischaemia detected)",
    "infection": "Moderate (infection present)",
    "ischaemia": "Moderate-Severe (ischaemia present -- reduced blood flow)",
    "both": "Severe (infection + ischaemia present -- highest risk combination)",
}


def predict_clinical_severity(model, img_array_preprocessed):
    """
    Runs the clinical severity model on a preprocessed image batch.

    Args:
        model: the loaded clinical severity Keras model (4-class softmax output).
        img_array_preprocessed: preprocessed image batch, shape (1, H, W, 3),
                                  already run through `preprocess_input`.

    Returns:
        result: dict with predicted_class, severity, and a probabilities dict
                for all 4 classes.
    """
    probs = model.predict(img_array_preprocessed, verbose=0)[0]
    predicted_index = int(np.argmax(probs))
    predicted_class = CLINICAL_CLASSES[predicted_index]

    return {
        "predicted_class": predicted_class,
        "severity": SEVERITY_MAP[predicted_class],
        "probabilities": {
            CLINICAL_CLASSES[i]: round(float(probs[i]) * 100, 2)
            for i in range(len(CLINICAL_CLASSES))
        },
    }


if __name__ == "__main__":
    print("This module is meant to be imported by app.py.")
    print("It expects a trained 'dfu_severity_clinical_model.h5' "
          "(see DFU_Severity_Clinical_Training.ipynb).")
