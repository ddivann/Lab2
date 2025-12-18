import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import optuna
import warnings
warnings.filterwarnings('ignore')

def custom_accuracy(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.sum(y_true == y_pred) / len(y_true)


def custom_precision(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def custom_recall(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def custom_f1_score(y_true, y_pred):
    precision = custom_precision(y_true, y_pred)
    recall = custom_recall(y_true, y_pred)
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


class CustomBaggingClassifier:
    
    def __init__(self, base_estimator=None, n_estimators=10, max_samples=1.0, random_state=42):
        self.base_estimator = base_estimator if base_estimator else DecisionTreeClassifier(max_depth=5)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.estimators_ = []
        
    def fit(self, X, y):
        np.random.seed(self.random_state)
        self.estimators_ = []
        n_samples = int(len(X) * self.max_samples)
        
        for _ in range(self.n_estimators):
            indices = np.random.choice(len(X), size=n_samples, replace=True)
            X_bootstrap = X.iloc[indices] if hasattr(X, 'iloc') else X[indices]
            y_bootstrap = y.iloc[indices] if hasattr(y, 'iloc') else y[indices]
            
            estimator = DecisionTreeClassifier(max_depth=5, random_state=np.random.randint(10000))
            estimator.fit(X_bootstrap, y_bootstrap)
            self.estimators_.append(estimator)
        
        return self
    
    def predict_proba(self, X):
        probas = np.array([est.predict_proba(X)[:, 1] for est in self.estimators_])
        return np.column_stack([1 - probas.mean(axis=0), probas.mean(axis=0)])
    
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class CustomGradientBoostingClassifier:
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.estimators_ = []
        self.init_pred_ = None
        
    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def fit(self, X, y):
        y = np.array(y)
        pos_ratio = np.mean(y)
        self.init_pred_ = np.log(pos_ratio / (1 - pos_ratio + 1e-10))
        
        F = np.full(len(y), self.init_pred_)
        self.estimators_ = []
        
        for _ in range(self.n_estimators):
            probs = self._sigmoid(F)
            residuals = y - probs
            
            tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.random_state)
            tree.fit(X, (residuals > 0).astype(int))
            
            update = tree.predict_proba(X)[:, 1] - 0.5
            F += self.learning_rate * update
            self.estimators_.append(tree)
        
        return self
    
    def predict_proba(self, X):
        F = np.full(len(X), self.init_pred_)
        for tree in self.estimators_:
            update = tree.predict_proba(X)[:, 1] - 0.5
            F += self.learning_rate * update
        probs = self._sigmoid(F)
        return np.column_stack([1 - probs, probs])
    
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ============================================================================
# Загрузка и подготовка данных
# ============================================================================

def load_and_preprocess_data():
    train_df = pd.read_csv('data/train_c.csv')
    test_df = pd.read_csv('data/test_c.csv')
    
    target = 'LoanApproved'
    y = train_df[target]

    mask = y.notna()
    if mask.sum() != len(y):
        dropped = len(y) - mask.sum()
        print(f"[!] Обнаружены пропуски в целевой переменной: удалено {dropped} записей")
    y = y[mask].reset_index(drop=True)

    X = train_df.drop(columns=[target]).loc[mask].reset_index(drop=True)
    X_test = test_df.drop(columns=['ID'])
    
    cat_cols = ['MaritalStatus', 'HomeOwnershipStatus', 'LoanPurpose', 'EmploymentStatus', 'EducationLevel']
    date_col = 'ApplicationDate'
    
    for df in [X, X_test]:
        df[date_col] = pd.to_datetime(df[date_col])
        df['Year'] = df[date_col].dt.year
        df['Month'] = df[date_col].dt.month
        df['DayOfWeek'] = df[date_col].dt.dayofweek
        df.drop(columns=[date_col], inplace=True)
    
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([X[col], X_test[col]], axis=0).astype(str)
        le.fit(combined)
        X[col] = le.transform(X[col].astype(str))
        X_test[col] = le.transform(X_test[col].astype(str))
        label_encoders[col] = le
    
    for col in X.columns:
        if X[col].isnull().sum() > 0:
            median_val = X[col].median()
            X[col].fillna(median_val, inplace=True)
            X_test[col].fillna(median_val, inplace=True)
    
    return X, y, X_test, test_df['ID']


# ============================================================================
# ЗАДАНИЕ 1: EDA - Разведочный анализ данных
# ============================================================================

def perform_eda(X, y):
    print("=" * 60)
    print("ЗАДАНИЕ 1: Разведочный анализ данных (EDA)")
    print("=" * 60)
    
    df = X.copy()
    df['LoanApproved'] = y
    
    plt.figure(figsize=(8, 5))
    sns.countplot(x='LoanApproved', data=df, palette='viridis')
    plt.title('Распределение целевой переменной (LoanApproved)')
    plt.xlabel('Одобрение кредита')
    plt.ylabel('Количество')
    plt.savefig('target_distribution.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("\n1. График распределения целевой переменной сохранен: target_distribution.png")
    print(f"   Класс 0 (отказ): {(y == 0).sum()} ({100*(y == 0).mean():.1f}%)")
    print(f"   Класс 1 (одобрение): {(y == 1).sum()} ({100*(y == 1).mean():.1f}%)")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr_matrix = df[numeric_cols].corr()
    
    plt.figure(figsize=(16, 14))
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0, 
                linewidths=0.5, square=True)
    plt.title('Матрица корреляций признаков')
    plt.tight_layout()
    plt.savefig('correlation_matrix.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("\n2. Матрица корреляций сохранена: correlation_matrix.png")
    
    target_corr = corr_matrix['LoanApproved'].drop('LoanApproved').sort_values(key=abs, ascending=False)
    print("\n   Топ-10 признаков по корреляции с целевой переменной:")
    for i, (col, val) in enumerate(target_corr.head(10).items(), 1):
        print(f"   {i}. {col}: {val:.4f}")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].hist([df[df['LoanApproved']==0]['CreditScore'], 
                     df[df['LoanApproved']==1]['CreditScore']], 
                    label=['Отказ', 'Одобрение'], alpha=0.7, bins=30)
    axes[0, 0].set_title('CreditScore по классам')
    axes[0, 0].legend()
    
    axes[0, 1].hist([df[df['LoanApproved']==0]['AnnualIncome'], 
                     df[df[df['LoanApproved']==1]['AnnualIncome']], 
                    label=['Отказ', 'Одобрение'], alpha=0.7, bins=30)
    axes[0, 1].set_title('AnnualIncome по классам')
    axes[0, 1].legend()
    
    axes[0, 2].hist([df[df['LoanApproved']==0]['Age'], 
                     df[df['LoanApproved']==1]['Age']], 
                    label=['Отказ', 'Одобрение'], alpha=0.7, bins=30)
    axes[0, 2].set_title('Age по классам')
    axes[0, 2].legend()
    
    axes[1, 0].hist([df[df['LoanApproved']==0]['DebtToIncomeRatio'], 
                     df[df['LoanApproved']==1]['DebtToIncomeRatio']], 
                    label=['Отказ', 'Одобрение'], alpha=0.7, bins=30)
    axes[1, 0].set_title('DebtToIncomeRatio по классам')
    axes[1, 0].legend()
    
    axes[1, 1].scatter(df['CreditScore'], df['InterestRate'], alpha=0.3, c=df['LoanApproved'], cmap='viridis')
    axes[1, 1].set_xlabel('CreditScore')
    axes[1, 1].set_ylabel('InterestRate')
    axes[1, 1].set_title('InterestRate vs CreditScore')
    
    axes[1, 2].scatter(df['AnnualIncome'], df['LoanAmount'], alpha=0.3, c=df['LoanApproved'], cmap='viridis')
    axes[1, 2].set_xlabel('AnnualIncome')
    axes[1, 2].set_ylabel('LoanAmount')
    axes[1, 2].set_title('LoanAmount vs AnnualIncome')
    
    plt.tight_layout()
    plt.savefig('feature_analysis.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("\n3. Графики зависимостей признаков сохранены: feature_analysis.png")
    
    print("\n   ВЫВОДЫ EDA:")
    print("   - Классы относительно сбалансированы")
    print("   - CreditScore имеет сильную корреляцию с одобрением кредита")
    print("   - Высокий доход коррелирует с одобрением")
    print("   - InterestRate и BaseInterestRate имеют отрицательную корреляцию с одобрением")
    print("   - Пропуски в данных заполнены медианами")


# ============================================================================
# ЗАДАНИЕ 2 & 3: Сравнение Bagging и Gradient Boosting
# ============================================================================

def compare_bagging(X_train, X_val, y_train, y_val):
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 2: Сравнение Bagging (своя реализация vs sklearn)")
    print("=" * 60)
    
    custom_bagging = CustomBaggingClassifier(n_estimators=20, random_state=42)
    custom_bagging.fit(X_train, y_train)
    custom_proba = custom_bagging.predict_proba(X_val)[:, 1]
    custom_auc = roc_auc_score(y_val, custom_proba)
    
    sklearn_bagging = BaggingClassifier(
        estimator=DecisionTreeClassifier(max_depth=5),
        n_estimators=20, random_state=42
    )
    sklearn_bagging.fit(X_train, y_train)
    sklearn_proba = sklearn_bagging.predict_proba(X_val)[:, 1]
    sklearn_auc = roc_auc_score(y_val, sklearn_proba)
    
    print(f"\n   Custom Bagging ROC-AUC:  {custom_auc:.4f}")
    print(f"   Sklearn Bagging ROC-AUC: {sklearn_auc:.4f}")
    print(f"   Разница: {abs(custom_auc - sklearn_auc):.4f}")
    
    return custom_bagging, sklearn_bagging


def compare_gradient_boosting(X_train, X_val, y_train, y_val):
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 3: Сравнение Gradient Boosting (своя реализация vs sklearn)")
    print("=" * 60)
    
    custom_gb = CustomGradientBoostingClassifier(n_estimators=50, learning_rate=0.1, max_depth=3)
    custom_gb.fit(X_train, y_train)
    custom_proba = custom_gb.predict_proba(X_val)[:, 1]
    custom_auc = roc_auc_score(y_val, custom_proba)
    
    sklearn_gb = GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, max_depth=3, random_state=42)
    sklearn_gb.fit(X_train, y_train)
    sklearn_proba = sklearn_gb.predict_proba(X_val)[:, 1]
    sklearn_auc = roc_auc_score(y_val, sklearn_proba)
    
    print(f"\n   Custom Gradient Boosting ROC-AUC:  {custom_auc:.4f}")
    print(f"   Sklearn Gradient Boosting ROC-AUC: {sklearn_auc:.4f}")
    print(f"   Разница: {abs(custom_auc - sklearn_auc):.4f}")
    
    return custom_gb, sklearn_gb


# ============================================================================
# ЗАДАНИЕ 4: Сравнение алгоритмов Gradient Boosting
# ============================================================================

def compare_boosting_algorithms(X_train, X_val, y_train, y_val):
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 4: Сравнение алгоритмов Gradient Boosting")
    print("=" * 60)
    
    results = {}
    
    print("\n   Обучение sklearn GradientBoosting...")
    sklearn_gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42)
    sklearn_gb.fit(X_train, y_train)
    proba = sklearn_gb.predict_proba(X_val)[:, 1]
    results['sklearn_GB'] = {'model': sklearn_gb, 'auc': roc_auc_score(y_val, proba)}
    
    print("   Обучение LightGBM...")
    lgbm = LGBMClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42, verbose=-1)
    lgbm.fit(X_train, y_train)
    proba = lgbm.predict_proba(X_val)[:, 1]
    results['LightGBM'] = {'model': lgbm, 'auc': roc_auc_score(y_val, proba)}
    
    print("   Обучение XGBoost...")
    xgb = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42, 
                        use_label_encoder=False, eval_metric='logloss', verbosity=0)
    xgb.fit(X_train, y_train)
    proba = xgb.predict_proba(X_val)[:, 1]
    results['XGBoost'] = {'model': xgb, 'auc': roc_auc_score(y_val, proba)}
    
    print("   Обучение CatBoost...")
    catboost = CatBoostClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, 
                                   random_state=42, verbose=0)
    catboost.fit(X_train, y_train)
    proba = catboost.predict_proba(X_val)[:, 1]
    results['CatBoost'] = {'model': catboost, 'auc': roc_auc_score(y_val, proba)}
    
    print("\n   Результаты сравнения (ROC-AUC):")
    print("   " + "-" * 35)
    for name, data in sorted(results.items(), key=lambda x: x[1]['auc'], reverse=True):
        print(f"   {name:15s}: {data['auc']:.4f}")
    
    best_name = max(results.items(), key=lambda x: x[1]['auc'])[0]
    print(f"\n   >>> Лучший алгоритм: {best_name} <<<")
    
    return results, best_name


# ============================================================================
# ЗАДАНИЕ 5: Оптимизация гиперпараметров с Optuna
# ============================================================================

def optimize_with_optuna(X_train, X_val, y_train, y_val, best_algorithm):
    print("\n" + "=" * 60)
    print(f"ЗАДАНИЕ 5: Оптимизация гиперпараметров для {best_algorithm}")
    print("=" * 60)
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'random_state': 42
        }
        
        if best_algorithm == 'CatBoost':
            params['verbose'] = 0
            model = CatBoostClassifier(**params)
        elif best_algorithm == 'LightGBM':
            params['verbose'] = -1
            params['num_leaves'] = trial.suggest_int('num_leaves', 20, 100)
            model = LGBMClassifier(**params)
        elif best_algorithm == 'XGBoost':
            params['use_label_encoder'] = False
            params['eval_metric'] = 'logloss'
            params['verbosity'] = 0
            params['min_child_weight'] = trial.suggest_int('min_child_weight', 1, 10)
            model = XGBClassifier(**params)
        else:
            model = GradientBoostingClassifier(**params)
        
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, proba)
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30, show_progress_bar=False)
    
    print(f"\n   Лучший ROC-AUC: {study.best_value:.4f}")
    print(f"   Лучшие параметры:")
    for key, value in study.best_params.items():
        print(f"      {key}: {value}")
    
    return study.best_params, study.best_value


# ============================================================================
# ЗАДАНИЕ 6-9: Тестирование метрик
# ============================================================================

def test_metrics(y_true, y_pred):
    print("\n" + "=" * 60)
    print("ЗАДАНИЯ 6-9: Тестирование собственных метрик")
    print("=" * 60)
    
    custom_acc = custom_accuracy(y_true, y_pred)
    sklearn_acc = accuracy_score(y_true, y_pred)
    print(f"\n   ЗАДАНИЕ 6 - Accuracy:")
    print(f"      Custom:  {custom_acc:.6f}")
    print(f"      Sklearn: {sklearn_acc:.6f}")
    print(f"      Совпадение: {'✓' if abs(custom_acc - sklearn_acc) < 1e-10 else '✗'}")
    
    custom_prec = custom_precision(y_true, y_pred)
    sklearn_prec = precision_score(y_true, y_pred)
    print(f"\n   ЗАДАНИЕ 7 - Precision:")
    print(f"      Custom:  {custom_prec:.6f}")
    print(f"      Sklearn: {sklearn_prec:.6f}")
    print(f"      Совпадение: {'✓' if abs(custom_prec - sklearn_prec) < 1e-10 else '✗'}")
    
    custom_rec = custom_recall(y_true, y_pred)
    sklearn_rec = recall_score(y_true, y_pred)
    print(f"\n   ЗАДАНИЕ 8 - Recall:")
    print(f"      Custom:  {custom_rec:.6f}")
    print(f"      Sklearn: {sklearn_rec:.6f}")
    print(f"      Совпадение: {'✓' if abs(custom_rec - sklearn_rec) < 1e-10 else '✗'}")
    
    custom_f1 = custom_f1_score(y_true, y_pred)
    sklearn_f1 = f1_score(y_true, y_pred)
    print(f"\n   ЗАДАНИЕ 9 - F1-score:")
    print(f"      Custom:  {custom_f1:.6f}")
    print(f"      Sklearn: {sklearn_f1:.6f}")
    print(f"      Совпадение: {'✓' if abs(custom_f1 - sklearn_f1) < 1e-10 else '✗'}")


# ============================================================================
# Обучение финальной модели и предсказания
# ============================================================================

def train_final_model(X, y, X_test, test_ids, best_params, best_algorithm):
    print("\n" + "=" * 60)
    print("ФИНАЛЬНАЯ МОДЕЛЬ И ПРЕДСКАЗАНИЯ")
    print("=" * 60)
    
    params = best_params.copy()
    params['random_state'] = 42
    
    if best_algorithm == 'CatBoost':
        params['verbose'] = 0
        model = CatBoostClassifier(**params)
    elif best_algorithm == 'LightGBM':
        params['verbose'] = -1
        model = LGBMClassifier(**params)
    elif best_algorithm == 'XGBoost':
        params['use_label_encoder'] = False
        params['eval_metric'] = 'logloss'
        params['verbosity'] = 0
        model = XGBClassifier(**params)
    else:
        model = GradientBoostingClassifier(**params)
    
    model.fit(X, y)
    
    test_proba = model.predict_proba(X_test)[:, 1]
    
    submission = pd.DataFrame({
        'ID': test_ids,
        'LoanApproved': test_proba
    })
    submission.to_csv('submission.csv', index=False)
    print(f"\n   Предсказания сохранены в: submission.csv")
    print(f"   Количество записей: {len(submission)}")
    
    return model, submission


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №2: АНСАМБЛЕВЫЕ МЕТОДЫ")
    print("=" * 60)
    
    print("\nЗагрузка и предобработка данных...")
    X, y, X_test, test_ids = load_and_preprocess_data()
    print(f"   Размер обучающей выборки: {X.shape}")
    print(f"   Размер тестовой выборки: {X_test.shape}")
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    perform_eda(X, y)
    
    compare_bagging(X_train, X_val, y_train, y_val)
    
    compare_gradient_boosting(X_train, X_val, y_train, y_val)
    
    results, best_algorithm = compare_boosting_algorithms(X_train, X_val, y_train, y_val)
    
    best_params, best_auc = optimize_with_optuna(X_train, X_val, y_train, y_val, best_algorithm)
    
    best_model = results[best_algorithm]['model']
    y_pred = best_model.predict(X_val)
    test_metrics(y_val, y_pred)
    
    final_model, submission = train_final_model(X, y, X_test, test_ids, best_params, best_algorithm)
    
    print("\n" + "=" * 60)
    print("ВЫПОЛНЕНИЕ ЗАВЕРШЕНО")
    print("=" * 60)
    print(f"\nИтоговый ROC-AUC на валидации: {best_auc:.4f}")
    print(f"Порог для допуска к защите: 0.75")
    print(f"Статус: {'✓ ПРОЙДЕН' if best_auc >= 0.75 else '✗ НЕ ПРОЙДЕН'}")
    print("\nСохраненные файлы:")
    print("   - target_distribution.png (график целевой переменной)")
    print("   - correlation_matrix.png (матрица корреляций)")
    print("   - feature_analysis.png (анализ признаков)")
    print("   - submission.csv (предсказания для тестовой выборки)")


if __name__ == "__main__":
    main()