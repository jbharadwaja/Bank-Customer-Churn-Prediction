"""
This script performs a machine learning workflow to predict customer churn.

It includes the following steps:
- Loading the dataset from a CSV file.
- Preprocessing the data, including handling missing values and one-hot encoding.
- Splitting the data into training, validation, and test sets.
- Scaling numerical features.
- Training and evaluating baseline models (Logistic Regression and Random Forest).
- Tuning a Random Forest model with class weighting.
- Training and evaluating a Random Forest model with upsampling.
- Training and evaluating the final model on the test set.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.utils import shuffle


def load_data(file_path):
    """Loads the dataset from a CSV file.

    Args:
        file_path (str): The path to the CSV file.

    Returns:
        pd.DataFrame: The loaded dataset.
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        df = pd.read_csv('Churn.csv')
    return df


def preprocess_data(df):
    """Preprocesses the data.

    This function performs the following steps:
    - Drops unnecessary columns ('RowNumber', 'CustomerId', 'Surname').
    - Fills missing values in the 'Tenure' column with the median.
    - Applies one-hot encoding to categorical features ('Geography', 'Gender').

    Args:
        df (pd.DataFrame): The input DataFrame.

    Returns:
        pd.DataFrame: The preprocessed DataFrame.
    """
    df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)
    df['Tenure'] = df['Tenure'].fillna(df['Tenure'].median())
    df_ohe = pd.get_dummies(
        df, columns=['Geography', 'Gender'], drop_first=True
    )
    return df_ohe


def split_data(df_ohe):
    """Splits the data into features and target, and then into train, validation, and test sets.

    Args:
        df_ohe (pd.DataFrame): The preprocessed DataFrame.

    Returns:
        tuple: A tuple containing the following DataFrames:
            - feature_train (pd.DataFrame): Training features.
            - feature_valid (pd.DataFrame): Validation features.
            - feature_test (pd.DataFrame): Test features.
            - target_train (pd.Series): Training target.
            - target_valid (pd.Series): Validation target.
            - target_test (pd.Series): Test target.
    """
    features = df_ohe.drop('Exited', axis=1).copy()
    target = df_ohe['Exited'].copy()

    feature_train, feature_temp, target_train, target_temp = train_test_split(
        features, target, test_size=0.4, random_state=12345, stratify=target
    )
    feature_valid, feature_test, target_valid, target_test = train_test_split(
        feature_temp,
        target_temp,
        test_size=0.5,
        random_state=12345,
        stratify=target_temp,
    )
    return (
        feature_train,
        feature_valid,
        feature_test,
        target_train,
        target_valid,
        target_test,
    )


def scale_features(feature_train, feature_valid, feature_test):
    """Scales the numerical features.

    Args:
        feature_train (pd.DataFrame): Training features.
        feature_valid (pd.DataFrame): Validation features.
        feature_test (pd.DataFrame): Test features.

    Returns:
        tuple: A tuple containing the scaled DataFrames:
            - feature_train_scaled (pd.DataFrame): Scaled training features.
            - feature_valid_scaled (pd.DataFrame): Scaled validation features.
            - feature_test_scaled (pd.DataFrame): Scaled test features.
    """
    numeric = [
        'CreditScore',
        'Age',
        'Tenure',
        'Balance',
        'NumOfProducts',
        'EstimatedSalary',
    ]
    scaler = StandardScaler()

    for col in numeric:
        feature_train[col] = feature_train[col].astype(float)
        feature_valid[col] = feature_valid[col].astype(float)
        feature_test[col] = feature_test[col].astype(float)

    feature_train.loc[:, numeric] = scaler.fit_transform(
        feature_train[numeric]
    )
    feature_valid.loc[:, numeric] = scaler.transform(feature_valid[numeric])
    feature_test.loc[:, numeric] = scaler.transform(feature_test[numeric])

    return feature_train, feature_valid, feature_test


def train_and_evaluate_baseline_models(
    feature_train, target_train, feature_valid, target_valid
):
    """Trains and evaluates baseline models.

    Args:
        feature_train (pd.DataFrame): Training features.
        target_train (pd.Series): Training target.
        feature_valid (pd.DataFrame): Validation features.
        target_valid (pd.Series): Validation target.
    """
    print('--- Baseline Model Performance (No Imbalance Correction) ---')

    lr_model = LogisticRegression(random_state=12345, solver='liblinear')
    lr_model.fit(feature_train, target_train)
    lr_preds = lr_model.predict(feature_valid)
    lr_f1 = f1_score(target_valid, lr_preds)
    lr_auc = roc_auc_score(
        target_valid, lr_model.predict_proba(feature_valid)[:, 1]
    )
    print(f'Logistic Regression F1: {lr_f1:.4f}, AUC-ROC: {lr_auc:.4f}')

    rf_model = RandomForestClassifier(random_state=12345, n_estimators=100)
    rf_model.fit(feature_train, target_train)
    rf_preds = rf_model.predict(feature_valid)
    rf_f1 = f1_score(target_valid, rf_preds)
    rf_auc = roc_auc_score(
        target_valid, rf_model.predict_proba(feature_valid)[:, 1]
    )
    print(f'Random Forest F1: {rf_f1:.4f}, AUC-ROC: {rf_auc:.4f}')


def tune_random_forest_with_class_weighting(
    feature_train, target_train, feature_valid, target_valid
):
    """Tunes a Random Forest model with class weighting.

    Args:
        feature_train (pd.DataFrame): Training features.
        target_train (pd.Series): Training target.
        feature_valid (pd.DataFrame): Validation features.
        target_valid (pd.Series): Validation target.

    Returns:
        dict: The best hyperparameters found.
    """
    print('\n--- Model Performance with Class Weighting ---')
    best_rf_f1 = 0
    best_params = {}
    for depth in range(5, 15, 2):
        for estimators in [50, 100, 150]:
            rf_weighted = RandomForestClassifier(
                random_state=12345,
                n_estimators=estimators,
                max_depth=depth,
                class_weight='balanced',
            )
            rf_weighted.fit(feature_train, target_train)
            preds = rf_weighted.predict(feature_valid)
            f1 = f1_score(target_valid, preds)
            if f1 > best_rf_f1:
                best_rf_f1 = f1
                best_params = {
                    'max_depth': depth,
                    'n_estimators': estimators,
                }
    print(
        f'Best Weighted Random Forest F1: {best_rf_f1:.4f} with params: {best_params}'
    )
    return best_params


def upsample(features, target, repeat):
    """Upsamples the minority class.

    Args:
        features (pd.DataFrame): The input features.
        target (pd.Series): The target variable.
        repeat (int): The number of times to repeat the minority class.

    Returns:
        tuple: A tuple containing the upsampled features and target.
    """
    features_zeros = features[target == 0]
    features_ones = features[target == 1]
    target_zeros = target[target == 0]
    target_ones = target[target == 1]

    features_upsampled = pd.concat(
        [features_zeros] + [features_ones] * repeat
    )
    target_upsampled = pd.concat([target_zeros] + [target_ones] * repeat)

    features_upsampled, target_upsampled = shuffle(
        features_upsampled, target_upsampled, random_state=12345
    )
    return features_upsampled, target_upsampled


def train_and_evaluate_upsampled_model(
    feature_train, target_train, feature_valid, target_valid, best_params
):
    """Trains and evaluates a model on upsampled data.

    Args:
        feature_train (pd.DataFrame): Training features.
        target_train (pd.Series): Training target.
        feature_valid (pd.DataFrame): Validation features.
        target_valid (pd.Series): Validation target.
        best_params (dict): The best hyperparameters found.
    """
    feature_train_upsampled, target_train_upsampled = upsample(
        feature_train, target_train, 4
    )
    print('\nNew balance of classes after upsampling:')
    print(target_train_upsampled.value_counts(normalize=True))

    rf_upsampled = RandomForestClassifier(
        random_state=12345,
        n_estimators=best_params['n_estimators'],
        max_depth=best_params['max_depth'],
    )
    rf_upsampled.fit(feature_train_upsampled, target_train_upsampled)

    upsampled_preds = rf_upsampled.predict(feature_valid)
    upsampled_f1 = f1_score(target_valid, upsampled_preds)
    print(f'Upsampled Random Forest F1: {upsampled_f1:.4f}')


def train_and_evaluate_final_model(
    feature_train,
    target_train,
    feature_valid,
    target_valid,
    feature_test,
    target_test,
    best_params,
):
    """Trains and evaluates the final model.

    Args:
        feature_train (pd.DataFrame): Training features.
        target_train (pd.Series): Training target.
        feature_valid (pd.DataFrame): Validation features.
        target_valid (pd.Series): Validation target.
        feature_test (pd.DataFrame): Test features.
        target_test (pd.Series): Test target.
        best_params (dict): The best hyperparameters found.
    """
    print('\n--- Final Model Testing ---')
    final_model = RandomForestClassifier(
        random_state=12345,
        n_estimators=best_params['n_estimators'],
        max_depth=best_params['max_depth'],
        class_weight='balanced',
    )

    feature_full_train = pd.concat([feature_train, feature_valid])
    target_full_train = pd.concat([target_train, target_valid])

    final_model.fit(feature_full_train, target_full_train)

    test_preds = final_model.predict(feature_test)
    final_f1 = f1_score(target_test, test_preds)
    final_auc = roc_auc_score(
        target_test, final_model.predict_proba(feature_test)[:, 1]
    )

    print(f'Final Model F1 Score on Test Set: {final_f1:.4f}')
    print(f'Final Model AUC-ROC on Test Set: {final_auc:.4f}')

    if final_f1 >= 0.59:
        print('\nCongratulations! The F1 score is above the 0.59 target.')
    else:
        print(
            '\nThe F1 score is below the target. Further tuning might be needed.'
        )


def main():
    """Main function to run the machine learning workflow."""
    pd.options.mode.chained_assignment = None

    df = load_data('datasets/Churn.csv')
    df_ohe = preprocess_data(df)

    (
        feature_train,
        feature_valid,
        feature_test,
        target_train,
        target_valid,
        target_test,
    ) = split_data(df_ohe)

    feature_train, feature_valid, feature_test = scale_features(
        feature_train, feature_valid, feature_test
    )

    train_and_evaluate_baseline_models(
        feature_train, target_train, feature_valid, target_valid
    )

    best_params = tune_random_forest_with_class_weighting(
        feature_train, target_train, feature_valid, target_valid
    )

    train_and_evaluate_upsampled_model(
        feature_train, target_train, feature_valid, target_valid, best_params
    )

    train_and_evaluate_final_model(
        feature_train,
        target_train,
        feature_valid,
        target_valid,
        feature_test,
        target_test,
        best_params,
    )


if __name__ == '__main__':
    main()
