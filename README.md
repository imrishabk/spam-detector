# Spam Detector

A model which detects spam, trained using spam datasets.

## Running the model

**To build the model:**

```bash
  uv run main.py
```

will automatically train the model if missing and then will direct you to interactive shell
where you can pass any text and know whether it is spam or not.

### Training Procedure

- Got 2 default dataset `./dataset/spam.csv` and `./dataset/spam.parquet` which contains classification labels.
- Loaded the dataset using pandas
- Convert the dataset to matrices with test size from the given argument (default: 0.25% will be used for testing)
- Created a pipeline by vectorizing using `TfidfVectorizer` and then classified using Naive Bayes classifier `MultinominalNB`
- Fit the training data into the pipeline
- Then create a prediction based of pipeline to give using the 25% test set
- Got the accuracy score from prediction and the label for the given test set
- Generated classification report using it and also confusion matrix which gives true negative out of prediction and output of the test that should've been.
- Dumped the model using joblib

### Proof of Work

When running the test of model from a test dataset containing **1500** data, I managed to achieve 99.07% accuracy from a test_dataset.
![Training/Test Results](https://raw.githubusercontent.com/imrishabk/spam-detector/refs/heads/master/assets/training_test.png)

### Limitations

This model is just a classifier so based on the training it can guess with some certainty. However, 100% accuracy is not guaranteed for all the constructed inputs.
