import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Ажиллах хүчний судалгааны ML лаборатори",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# CUSTOM CSS / COLORS
# -----------------------------
st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    h1, h2, h3 {
        color: #123a63;
    }

    .stApp {
        background-color: #f7f9fc;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #e8f1fb 0%, #dcecf8 100%);
    }

    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #d6e4f0;
        padding: 12px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }

    div.stButton > button {
        background-color: #1f77b4;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }

    div.stDownloadButton > button {
        background-color: #2e8b57;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }

    .stAlert {
        border-radius: 10px;
    }

    div[data-testid="stExpander"] {
        background-color: #ffffff;
        border: 1px solid #dde7f0;
        border-radius: 10px;
    }

    button[data-baseweb="tab"] {
        background-color: #edf4fb;
        border-radius: 8px 8px 0 0;
        margin-right: 4px;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #cfe3f6;
        color: #123a63;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

st.title("📊 Ажиллах хүчний судалгааны ML лаборатори")
st.caption("Ажиллах хүчний оролцоог тайлбарлах машин сургалтын загваруудыг харьцуулах, хувьсагч сонгох, дүрслэн шинжлэх интерактив вэб апп.")

# -----------------------------
# CONSTANTS
# -----------------------------
DATA_PATH = "кейс.xlsx"
TARGET = "workforce"

REGION_COLS = ["ulaanbaatar", "province_capital", "soum_capital", "countryside"]
EDU_COLS = ["no_highschool", "highschool", "bachelors", "above_bachelors"]

REGION_REFERENCE = "countryside"
EDU_REFERENCE = "above_bachelors"

COLUMN_DESCRIPTIONS = {
    "workforce": "1 = ажиллах хүчинд орсон, 0 = ажиллах хүчинд ороогүй",
    "sex": "0 = эмэгтэй, 1 = эрэгтэй",
    "age": "Нас",
    "marriage_status": "Гэрлэлтийн байдлын кодчилсон хувьсагч",
    "handicapped": "0 = үгүй, 1 = тийм",
    "ulaanbaatar": "1 = Улаанбаатар",
    "province_capital": "1 = Аймгийн төв",
    "soum_capital": "1 = Сумын төв",
    "countryside": "1 = Хөдөө орон нутаг",
    "no_highschool": "1 = Бүрэн дунд боловсролгүй",
    "highschool": "1 = Бүрэн дунд боловсролтой",
    "bachelors": "1 = Бакалавр",
    "above_bachelors": "1 = Бакалавраас дээш",
}

# -----------------------------
# DATA LOADER
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_excel(DATA_PATH)
    df = df.dropna(how="all").copy()

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

df = load_data()

# -----------------------------
# FULL DATA VIEW (TOP SECTION)
# -----------------------------
st.header("Шинжилгээнд ашиглагдсан өгөгдөл")

with st.expander("Бүтэн өгөгдлийг харах"):
    st.write("Энэ нь одоогоор аппликэйшнд ачаалагдсан бүрэн өгөгдөл юм.")
    st.dataframe(df, use_container_width=True)

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("Тохиргоо")

show_dataset = st.sidebar.checkbox("Өгөгдлийн урьдчилсан харагдац үзүүлэх", value=False)
test_size = st.sidebar.slider("Туршилтын өгөгдлийн хувь", 0.10, 0.50, 0.30, 0.05)
random_state = st.sidebar.number_input("Санамсаргүй үрийн утга", min_value=1, max_value=9999, value=42)
use_reference_dummies = st.sidebar.checkbox(
    "Логистик тайлбарлалтанд зориулж reference dummy-г автоматаар хасах",
    value=True,
    help="Хэрэв бүсийн бүх dummy эсвэл боловсролын бүх dummy сонгогдсон бол логистик регрессийн dummy variable trap-оос сэргийлэхийн тулд нэг reference хувьсагч автоматаар хасагдана."
)

st.sidebar.subheader("Насны боловсруулалт")
age_mode = st.sidebar.selectbox(
    "Насыг хэрхэн ашиглах вэ",
    ["Шууд нас", "Зөвхөн стандартчилсан нас", "Насны бүлэг", "Нас + насны квадрат"],
    index=0,
    help="Нас нь тасралтгүй хувьсагч тул tree-based importance дээр давамгайлах тохиолдол байдаг. Насны бүлэг эсвэл permutation importance ашиглавал харьцуулалт илүү шударга болдог."
)

importance_method = st.sidebar.selectbox(
    "Хувьсагчийн ач холбогдол тооцох арга",
    ["Загварт суурилсан", "Permutation importance"],
    index=1,
    help="Тасралтгүй хувьсагчийг dummy хувьсагчтай харьцуулахад permutation importance нь ихэвчлэн илүү шударга байдаг."
)

all_features = [c for c in df.columns if c != TARGET]
default_features = ["sex", "age", "marriage_status", "handicapped",
                    "ulaanbaatar", "province_capital", "soum_capital",
                    "no_highschool", "highschool", "bachelors"]

selected_features = st.sidebar.multiselect(
    "Тайлбарлагч хувьсагчуудыг сонгох",
    options=all_features,
    default=default_features
)

selected_models = st.sidebar.multiselect(
    "Харьцуулах загваруудаа сонгох",
    options=["Logistic Regression", "Random Forest", "SVM"],
    default=["Logistic Regression", "Random Forest", "SVM"]
)

# Logistic controls
st.sidebar.subheader("Логистик регрессийн тохиргоо")
penalty = st.sidebar.selectbox("Penalty", ["l2", "l1", "none"], index=0)
C_value = st.sidebar.slider("C (regularization-ийн урвуу хэмжээ)", 0.01, 10.0, 1.00, 0.01)
solver_option = st.sidebar.selectbox("Solver", ["lbfgs", "liblinear", "saga"], index=0)

# RF controls
st.sidebar.subheader("Санамсаргүй ойн тохиргоо")
rf_trees = st.sidebar.slider("Модны тоо", 50, 500, 200, 10)
rf_depth = st.sidebar.selectbox("Хамгийн их гүн", [None, 3, 5, 8, 12, 20], index=0)

# SVM controls
st.sidebar.subheader("SVM тохиргоо")
svm_C = st.sidebar.slider("SVM C", 0.1, 10.0, 1.0, 0.1)
svm_kernel = st.sidebar.selectbox("SVM цөм", ["rbf", "linear"], index=0)

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def maybe_drop_reference_categories(feature_list):
    feature_list = feature_list.copy()

    region_selected = set(REGION_COLS).issubset(set(feature_list))
    edu_selected = set(EDU_COLS).issubset(set(feature_list))

    dropped = []

    if use_reference_dummies and region_selected and REGION_REFERENCE in feature_list:
        feature_list.remove(REGION_REFERENCE)
        dropped.append(REGION_REFERENCE)

    if use_reference_dummies and edu_selected and EDU_REFERENCE in feature_list:
        feature_list.remove(EDU_REFERENCE)
        dropped.append(EDU_REFERENCE)

    return feature_list, dropped


def add_age_features(X):
    X = X.copy()
    if "age" not in X.columns:
        return X

    if age_mode == "Шууд нас":
        return X

    if age_mode == "Зөвхөн стандартчилсан нас":
        return X

    if age_mode == "Насны бүлэг":
        age_bins = [14, 24, 34, 44, 54, 64, 74, 120]
        age_labels = ["15-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"]
        age_group = pd.cut(X["age"], bins=age_bins, labels=age_labels)
        age_dummies = pd.get_dummies(age_group, prefix="age_group", drop_first=True)
        X = X.drop(columns=["age"])
        X = pd.concat([X, age_dummies], axis=1)
        return X

    if age_mode == "Нас + насны квадрат":
        X["age_squared"] = X["age"] ** 2
        return X

    return X


def build_model(model_name):
    if model_name == "Logistic Regression":
        chosen_penalty = None if penalty == "none" else penalty
        chosen_solver = solver_option

        if penalty == "l1" and solver_option == "lbfgs":
            chosen_solver = "liblinear"

        model = LogisticRegression(
            penalty=chosen_penalty,
            C=C_value,
            solver=chosen_solver,
            max_iter=3000,
            random_state=random_state
        )
        needs_scaling = True

    elif model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=rf_trees,
            max_depth=rf_depth,
            random_state=random_state,
            n_jobs=-1
        )
        needs_scaling = False

    elif model_name == "SVM":
        model = SVC(
            C=svm_C,
            kernel=svm_kernel,
            probability=True,
            random_state=random_state
        )
        needs_scaling = True

    else:
        raise ValueError("Тодорхойгүй загвар")

    steps = [("imputer", SimpleImputer(strategy="median"))]
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))

    return Pipeline(steps)


def get_scores(model_pipe, X_test):
    if hasattr(model_pipe, "predict_proba"):
        return model_pipe.predict_proba(X_test)[:, 1]
    if hasattr(model_pipe, "decision_function"):
        raw = model_pipe.decision_function(X_test)
        raw = np.asarray(raw, dtype=float)
        if np.max(raw) == np.min(raw):
            return np.repeat(0.5, len(raw))
        return (raw - np.min(raw)) / (np.max(raw) - np.min(raw))
    return None


def cap_curve_data(y_true, y_score):
    cap_df = pd.DataFrame({"y_true": y_true.reset_index(drop=True), "y_score": y_score})
    cap_df = cap_df.sort_values("y_score", ascending=False).reset_index(drop=True)
    cap_df["cum_positive"] = cap_df["y_true"].cumsum()
    total_positive = cap_df["y_true"].sum()
    if total_positive == 0:
        cap_df["cum_positive_rate"] = 0
    else:
        cap_df["cum_positive_rate"] = cap_df["cum_positive"] / total_positive
    cap_df["population_percentage"] = np.arange(1, len(cap_df) + 1) / len(cap_df)
    return cap_df


def jitter(values, amount=0.03):
    rng = np.random.default_rng(42)
    return values + rng.uniform(-amount, amount, size=len(values))


def feature_importance_table(trained_pipe, feature_names, model_name, X_test=None, y_test=None):
    model = trained_pipe.named_steps["model"]

    if importance_method == "Permutation importance" and X_test is not None and y_test is not None:
        pi = permutation_importance(
            trained_pipe,
            X_test,
            y_test,
            n_repeats=10,
            random_state=random_state,
            scoring="accuracy"
        )
        out = pd.DataFrame({
            "хувьсагч": feature_names,
            "ач_холбогдол": pi.importances_mean,
            "std": pi.importances_std
        }).sort_values("ач_холбогдол", ascending=False)
        return out

    if model_name == "Logistic Regression":
        coefs = model.coef_[0]
        out = pd.DataFrame({
            "хувьсагч": feature_names,
            "коэффициент": coefs,
            "абсолют_коэффициент": np.abs(coefs)
        }).sort_values("абсолют_коэффициент", ascending=False)
        return out

    if model_name == "Random Forest":
        importances = model.feature_importances_
        out = pd.DataFrame({
            "хувьсагч": feature_names,
            "ач_холбогдол": importances
        }).sort_values("ач_холбогдол", ascending=False)
        return out

    if model_name == "SVM" and hasattr(model, "coef_"):
        coefs = model.coef_[0]
        out = pd.DataFrame({
            "хувьсагч": feature_names,
            "коэффициент": coefs,
            "абсолют_коэффициент": np.abs(coefs)
        }).sort_values("абсолют_коэффициент", ascending=False)
        return out

    return None


def plot_binary_target_relationship(df_plot, x_var, y_var):
    x_is_low_card = df_plot[x_var].nunique(dropna=True) <= 12
    x_is_binary = df_plot[x_var].nunique(dropna=True) <= 2

    plot_choice = st.selectbox(
        "Хоёртын target-д тохирох графикийг сонгох",
        [
            "Ангилал / интервал тус бүрийн ажиллах хүчний түвшин",
            "Ажиллах хүчний бүлгээр X-ийн тархалт",
            "Jitter-тэй хоёртын scatter",
            "Хавсарсан хүснэгт"
        ]
    )

    if plot_choice == "Ангилал / интервал тус бүрийн ажиллах хүчний түвшин":
        fig, ax = plt.subplots()

        if x_is_low_card:
            rate = df_plot.groupby(x_var, dropna=False)[y_var].mean()
            count = df_plot.groupby(x_var, dropna=False)[y_var].size()
            ax.bar(rate.index.astype(str), rate.values)
            ax.set_xlabel(x_var)
            ax.set_ylabel(f"{y_var}-ийн дундаж")
            ax.set_title(f"{x_var} бүрээрх {y_var}-ийн түвшин")
            st.pyplot(fig)

            show_tbl = pd.DataFrame({
                x_var: rate.index.astype(str),
                "ажиллах_хүчний_түвшин": rate.values,
                "тоо": count.values
            })
            st.dataframe(show_tbl, use_container_width=True)
        else:
            temp = df_plot[[x_var, y_var]].dropna().copy()
            temp["x_bin"] = pd.cut(temp[x_var], bins=10)
            rate = temp.groupby("x_bin", observed=False)[y_var].mean()
            count = temp.groupby("x_bin", observed=False)[y_var].size()
            ax.plot(rate.index.astype(str), rate.values, marker="o")
            ax.set_xlabel(f"{x_var}-ийн интервал")
            ax.set_ylabel(f"{y_var}-ийн дундаж")
            ax.set_title(f"{x_var}-ийн интервал бүрээрх {y_var}-ийн түвшин")
            ax.tick_params(axis='x', rotation=45)
            st.pyplot(fig)

            show_tbl = pd.DataFrame({
                "интервал": rate.index.astype(str),
                "ажиллах_хүчний_түвшин": rate.values,
                "тоо": count.values
            })
            st.dataframe(show_tbl, use_container_width=True)

    elif plot_choice == "Ажиллах хүчний бүлгээр X-ийн тархалт":
        fig, ax = plt.subplots()
        temp = df_plot[[x_var, y_var]].dropna().copy()
        g0 = temp.loc[temp[y_var] == 0, x_var]
        g1 = temp.loc[temp[y_var] == 1, x_var]

        if x_is_low_card:
            ct = pd.crosstab(temp[x_var], temp[y_var], normalize="index")
            ct.plot(kind="bar", ax=ax)
            ax.set_xlabel(x_var)
            ax.set_ylabel("Хувь")
            ax.set_title(f"{x_var}-аар ангилсан ажиллах хүчний бүтэц")
            st.pyplot(fig)
            st.dataframe(ct, use_container_width=True)
        else:
            ax.hist(g0, bins=20, alpha=0.6, label=f"{y_var}=0")
            ax.hist(g1, bins=20, alpha=0.6, label=f"{y_var}=1")
            ax.set_xlabel(x_var)
            ax.set_ylabel("Тоо")
            ax.set_title(f"{x_var}-ийн тархалт: ажиллах хүчний бүлгээр")
            ax.legend()
            st.pyplot(fig)

    elif plot_choice == "Jitter-тэй хоёртын scatter":
        fig, ax = plt.subplots()
        x_vals = df_plot[x_var].astype(float).copy()
        y_vals = jitter(df_plot[y_var].astype(float).values, amount=0.03)
        if x_is_binary:
            x_vals = jitter(x_vals.values, amount=0.03)
        ax.scatter(x_vals, y_vals, alpha=0.15)
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        ax.set_title(f"Jitter график: {y_var} ба {x_var}")
        st.pyplot(fig)

    elif plot_choice == "Хавсарсан хүснэгт":
        if x_is_low_card:
            ct = pd.crosstab(df_plot[x_var], df_plot[y_var], margins=True)
            ct_prop = pd.crosstab(df_plot[x_var], df_plot[y_var], normalize="index")
            st.subheader("Тоо хэмжээ")
            st.dataframe(ct, use_container_width=True)
            st.subheader("Мөрийн хувь")
            st.dataframe(ct_prop, use_container_width=True)
        else:
            st.info("Хавсарсан хүснэгт нь X хувьсагч цөөн ангилалтай үед илүү тохиромжтой.")

# -----------------------------
# DATA SUMMARY
# -----------------------------
top_left, top_mid, top_right = st.columns(3)
top_left.metric("Мөрийн тоо", f"{len(df):,}")
top_mid.metric("Баганын тоо", len(df.columns))
top_right.metric("Ажиллах хүчний түвшин", f"{df[TARGET].mean() * 100:.1f}%")

with st.expander("Хувьсагчийн тайлбар"):
    desc_df = pd.DataFrame({
        "хувьсагч": list(COLUMN_DESCRIPTIONS.keys()),
        "утга": list(COLUMN_DESCRIPTIONS.values())
    })
    st.dataframe(desc_df, use_container_width=True)

if show_dataset:
    st.subheader("Өгөгдлийн урьдчилсан харагдац")
    st.dataframe(df.head(25), use_container_width=True)

# -----------------------------
# MODELING
# -----------------------------
st.header("1) Загваруудын харьцуулалт")

if len(selected_features) == 0:
    st.warning("Дор хаяж нэг тайлбарлагч хувьсагч сонгоно уу.")
    st.stop()

if len(selected_models) == 0:
    st.warning("Дор хаяж нэг загвар сонгоно уу.")
    st.stop()

model_features, dropped_refs = maybe_drop_reference_categories(selected_features)

if dropped_refs:
    st.info(
        "Логистик тайлбарлалтыг цэвэр байлгахын тулд reference ангиллууд автоматаар хасагдлаа: "
        + ", ".join(dropped_refs)
    )

X = df[model_features].copy()
X = add_age_features(X)
y = df[TARGET].astype(int).copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=test_size,
    random_state=random_state,
    stratify=y
)

results = []
trained_models = {}

for model_name in selected_models:
    pipe = build_model(model_name)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_score = get_scores(pipe, X_test)

    row = {
        "загвар": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    if y_score is not None:
        row["roc_auc"] = roc_auc_score(y_test, y_score)

    results.append(row)
    trained_models[model_name] = {
        "pipe": pipe,
        "y_pred": y_pred,
        "y_score": y_score
    }

results_df = pd.DataFrame(results).sort_values(
    by=["accuracy", "roc_auc"] if "roc_auc" in pd.DataFrame(results).columns else ["accuracy"],
    ascending=False
).reset_index(drop=True)

st.subheader("Үзүүлэлтийн хүснэгт")
st.dataframe(
    results_df.style.format({
        "accuracy": "{:.3f}",
        "precision": "{:.3f}",
        "recall": "{:.3f}",
        "f1": "{:.3f}",
        "roc_auc": "{:.3f}",
    }),
    use_container_width=True
)

best_model_name = results_df.loc[0, "загвар"]
st.success(f"Одоогийн эрэмбээр хамгийн сайн үзүүлэлттэй загвар: {best_model_name}")

if "age" in selected_features:
    st.caption(
        "Хэрэв нас хувьсагчийн importance хэт давамгай харагдаж байвал энэ нь нас үнэхээр хүчтэй тайлбарлагч байж болохын зэрэгцээ "
        "tree-based загварт тасралтгүй хувьсагч олон хуваалт хийх боломжтой байдагтай холбоотой. "
        "Permutation importance эсвэл насны бүлэг ашиглавал илүү шударга харьцуулалт гардаг."
    )

# -----------------------------
# DETAILED MODEL VIEW
# -----------------------------
st.header("2) Дэлгэрэнгүй оношилгоо")

diagnostic_model = st.selectbox(
    "Дэлгэрэнгүй график харах загвараа сонгох",
    options=selected_models,
    index=selected_models.index(best_model_name) if best_model_name in selected_models else 0
)

chosen = trained_models[diagnostic_model]
chosen_pipe = chosen["pipe"]
chosen_pred = chosen["y_pred"]
chosen_score = chosen["y_score"]

col1, col2 = st.columns(2)

with col1:
    st.subheader("Эндүүрлийн матриц")
    fig_cm, ax_cm = plt.subplots()
    ConfusionMatrixDisplay.from_estimator(chosen_pipe, X_test, y_test, ax=ax_cm)
    st.pyplot(fig_cm)

with col2:
    st.subheader("CAP муруй")
    if chosen_score is not None:
        cap_df = cap_curve_data(y_test, chosen_score)
        fig_cap, ax_cap = plt.subplots()
        ax_cap.plot(cap_df["population_percentage"], cap_df["cum_positive_rate"], label="Загвар")
        ax_cap.plot([0, 1], [0, 1], linestyle="--", label="Санамсаргүй")
        ax_cap.set_xlabel("Хүн амын хуримтлагдсан хувь")
        ax_cap.set_ylabel("Эерэг тохиолдлын хуримтлагдсан хувь")
        ax_cap.legend()
        st.pyplot(fig_cap)
    else:
        st.info("Энэ загварт CAP муруй боломжгүй байна.")

col3, col4 = st.columns(2)

with col3:
    st.subheader("ROC муруй")
    if chosen_score is not None:
        fig_roc, ax_roc = plt.subplots()
        RocCurveDisplay.from_estimator(chosen_pipe, X_test, y_test, ax=ax_roc)
        st.pyplot(fig_roc)
    else:
        st.info("Энэ загварт ROC муруй боломжгүй байна.")

with col4:
    st.subheader("Precision-Recall муруй")
    if chosen_score is not None:
        fig_pr, ax_pr = plt.subplots()
        PrecisionRecallDisplay.from_estimator(chosen_pipe, X_test, y_test, ax=ax_pr)
        st.pyplot(fig_pr)
    else:
        st.info("Энэ загварт Precision-Recall муруй боломжгүй байна.")

# -----------------------------
# FEATURE IMPORTANCE / COEFS
# -----------------------------
st.header("3) Хувьсагчийн ач холбогдол")

importance_df = feature_importance_table(chosen_pipe, X.columns.tolist(), diagnostic_model, X_test, y_test)

if importance_df is not None:
    st.dataframe(importance_df.head(20), use_container_width=True)

    fig_imp, ax_imp = plt.subplots()
    plot_df = importance_df.head(10).iloc[::-1]

    if "ач_холбогдол" in plot_df.columns:
        ax_imp.barh(plot_df["хувьсагч"], plot_df["ач_холбогдол"])
        ax_imp.set_xlabel("Ач холбогдол")
    else:
        ax_imp.barh(plot_df["хувьсагч"], plot_df["абсолют_коэффициент"])
        ax_imp.set_xlabel("Абсолют коэффициент")

    ax_imp.set_ylabel("Хувьсагч")
    ax_imp.set_title(f"Хамгийн чухал хувьсагчууд: {diagnostic_model}")
    st.pyplot(fig_imp)
else:
    st.info("Энэ тохиргоонд уг загварт энгийн variable importance хүснэгт гаргах боломжгүй байна.")

# -----------------------------
# LOGISTIC EXTRA SECTIONS
# -----------------------------
if "Logistic Regression" in selected_models:
    st.header("4) Логистик регрессийн нэмэлт шинжилгээ")

    logistic_pipe = trained_models["Logistic Regression"]["pipe"]

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Логистик коэффициентүүд")
        log_imp = feature_importance_table(
            logistic_pipe,
            X.columns.tolist(),
            "Logistic Regression",
            X_test,
            y_test
        )
        if log_imp is not None:
            st.dataframe(log_imp.head(15), use_container_width=True)

    with c2:
        st.subheader("Optimization аргын харьцуулалт")
        alt_lr = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, solver="lbfgs", random_state=random_state))
        ])
        gd_lr = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SGDClassifier(loss="log_loss", max_iter=3000, random_state=random_state))
        ])

        alt_lr.fit(X_train, y_train)
        gd_lr.fit(X_train, y_train)

        st.write(f"Newton төрлийн логистик (lbfgs) accuracy: **{accuracy_score(y_test, alt_lr.predict(X_test)):.3f}**")
        st.write(f"Gradient descent логистик accuracy: **{accuracy_score(y_test, gd_lr.predict(X_test)):.3f}**")

    st.subheader("Олон шугаман хамаарлын demo")
    X_multi = X_train.copy()

    if X_multi.shape[1] >= 1:
        base_col = X_multi.columns[0]
        X_multi["correlated_feature_demo"] = X_multi[base_col] * 0.95

        demo_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=random_state))
        ])
        demo_pipe.fit(X_multi, y_train)

        original_model = logistic_pipe.named_steps["model"]
        demo_model = demo_pipe.named_steps["model"]

        st.write(f"Эхний коэффициент ({base_col}): **{original_model.coef_[0][0]:.4f}**")
        st.write(f"Өндөр хамааралтай шинэ хувьсагч нэмсний дараа: **{demo_model.coef_[0][0]:.4f}**")
        st.caption("Хэрэв өндөр хамааралтай хувьсагч нэмэхэд коэффициент мэдэгдэхүйц өөрчлөгдвөл multicollinearity-ийн нөлөө байгааг илтгэнэ.")

# -----------------------------
# VISUAL ANALYSIS
# -----------------------------
st.header("5) Хувьсагчдын хамаарал ба графикууд")

tab1, tab2, tab3 = st.tabs(["Хамаарлын график", "Корреляцийн heatmap", "Хураангуй хүснэгт"])

with tab1:
    x_var = st.selectbox("X хувьсагч", options=df.columns, index=df.columns.get_loc("age") if "age" in df.columns else 0)
    y_var = st.selectbox("Y хувьсагч", options=df.columns, index=df.columns.get_loc(TARGET))

    y_is_binary = df[y_var].dropna().nunique() <= 2

    if y_is_binary:
        plot_binary_target_relationship(df, x_var, y_var)
    else:
        graph_type = st.selectbox(
            "Графикийн төрлийг сонгох",
            ["Scatter", "Box plot", "Histogram", "Дундажийн bar chart"]
        )

        fig_rel, ax_rel = plt.subplots()

        if graph_type == "Scatter":
            x_vals = df[x_var].astype(float).copy()
            y_vals = df[y_var].astype(float).copy()

            if df[x_var].nunique() <= 5:
                x_vals = jitter(x_vals.values)
            if df[y_var].nunique() <= 5:
                y_vals = jitter(y_vals.values)

            ax_rel.scatter(x_vals, y_vals, alpha=0.15)
            ax_rel.set_xlabel(x_var)
            ax_rel.set_ylabel(y_var)
            ax_rel.set_title(f"Scatter график: {y_var} ба {x_var}")

        elif graph_type == "Box plot":
            if df[x_var].nunique() <= 12:
                groups = [df.loc[df[x_var] == val, y_var].dropna() for val in sorted(df[x_var].dropna().unique())]
                labels = [str(val) for val in sorted(df[x_var].dropna().unique())]
                ax_rel.boxplot(groups, labels=labels)
                ax_rel.set_xlabel(x_var)
                ax_rel.set_ylabel(y_var)
                ax_rel.set_title(f"{x_var}-аар ангилсан {y_var}-ийн box plot")
            else:
                st.warning("Box plot нь X хувьсагч цөөн ангилалтай үед илүү тохиромжтой.")
                plt.close(fig_rel)
                fig_rel = None

        elif graph_type == "Histogram":
            ax_rel.hist(df[x_var].dropna(), bins=30)
            ax_rel.set_xlabel(x_var)
            ax_rel.set_ylabel("Тоо")
            ax_rel.set_title(f"Histogram: {x_var}")

        elif graph_type == "Дундажийн bar chart":
            if df[x_var].nunique() <= 12:
                means = df.groupby(x_var, dropna=False)[y_var].mean()
                ax_rel.bar(means.index.astype(str), means.values)
                ax_rel.set_xlabel(x_var)
                ax_rel.set_ylabel(f"{y_var}-ийн дундаж")
                ax_rel.set_title(f"{x_var} бүрээрх {y_var}-ийн дундаж")
            else:
                st.warning("Bar chart нь X хувьсагч цөөн ангилалтай үед илүү тохиромжтой.")
                plt.close(fig_rel)
                fig_rel = None

        if fig_rel is not None:
            st.pyplot(fig_rel)

with tab2:
    corr_cols = st.multiselect(
        "Корреляцийн матрицад оруулах хувьсагчдыг сонгох",
        options=df.columns.tolist(),
        default=[TARGET, "sex", "age", "marriage_status", "handicapped"]
    )

    if len(corr_cols) >= 2:
        corr_df = df[corr_cols].corr(numeric_only=True)

        fig_hm, ax_hm = plt.subplots(figsize=(8, 6))
        im = ax_hm.imshow(corr_df, aspect="auto")
        ax_hm.set_xticks(range(len(corr_df.columns)))
        ax_hm.set_xticklabels(corr_df.columns, rotation=45, ha="right")
        ax_hm.set_yticks(range(len(corr_df.index)))
        ax_hm.set_yticklabels(corr_df.index)
        ax_hm.set_title("Корреляцийн heatmap")
        plt.colorbar(im)
        st.pyplot(fig_hm)

        st.dataframe(corr_df.style.format("{:.3f}"), use_container_width=True)
    else:
        st.info("Корреляцийн матриц байгуулахын тулд дор хаяж хоёр хувьсагч сонгоно уу.")

with tab3:
    summary_cols = st.multiselect(
        "Хураангуй статистикт оруулах хувьсагчдыг сонгох",
        options=df.columns.tolist(),
        default=[TARGET, "sex", "age", "marriage_status", "handicapped"]
    )
    if len(summary_cols) > 0:
        st.dataframe(df[summary_cols].describe(include="all").T, use_container_width=True)

# -----------------------------
# GROUP IMPORTANCE / DECOMPOSITION
# -----------------------------
st.header("6) Аль хувьсагчийн бүлэг илүү чухал вэ?")

st.caption(
    "Энэ хэсэг нь бүс нутаг, боловсрол зэрэг хувьсагчдын бүлгүүдийн таамаглах чадварт оруулах хувь нэмрийг харьцуулна. "
    "Жишээлбэл боловсрол уу, бүс нутаг уу гэдгийг харьцуулж үзэхэд тохиромжтой."
)

available_groups = {
    "Бүс нутаг": [c for c in REGION_COLS if c in df.columns],
    "Боловсрол": [c for c in EDU_COLS if c in df.columns],
    "Хүн ам зүйн хувьсагчид": [c for c in ["sex", "age", "marriage_status", "handicapped"] if c in df.columns],
}

group_rows = []
selected_feature_set = set(model_features)

for group_name, group_cols in available_groups.items():
    present_cols = [c for c in group_cols if c in selected_feature_set]
    group_rows.append({
        "бүлэг": group_name,
        "боломжит_баганууд": ", ".join(group_cols) if group_cols else "(байхгүй)",
        "сонгогдсон_баганууд": ", ".join(present_cols) if present_cols else "(байхгүй)"
    })

st.dataframe(pd.DataFrame(group_rows), use_container_width=True)

decomp_model_name = st.selectbox(
    "Бүлгийн харьцуулалтад ашиглах загвар",
    options=selected_models,
    index=selected_models.index(best_model_name) if best_model_name in selected_models else 0,
    key="decomp_model_name"
)

base_candidate_cols = [c for c in selected_features if c not in REGION_COLS + EDU_COLS]
default_base_cols = [c for c in ["sex", "age", "marriage_status", "handicapped"] if c in base_candidate_cols]

base_controls = st.multiselect(
    "Суурь / хяналтын хувьсагчуудыг сонгох",
    options=base_candidate_cols,
    default=default_base_cols,
    help="Эдгээр хувьсагчид бүх харьцуулалтын загварт тогтмол орно."
)

compare_region = st.checkbox("Бүс нутгийн блокийг харьцуулах", value=True)
compare_education = st.checkbox("Боловсролын блокийг харьцуулах", value=True)

region_block = [c for c in REGION_COLS if c in selected_features]
education_block = [c for c in EDU_COLS if c in selected_features]

comparison_specs = [("Суурь загвар", base_controls)]

if compare_region and len(region_block) > 0:
    comparison_specs.append(("Суурь + Бүс нутаг", base_controls + region_block))

if compare_education and len(education_block) > 0:
    comparison_specs.append(("Суурь + Боловсрол", base_controls + education_block))

if compare_region and compare_education and len(region_block) > 0 and len(education_block) > 0:
    comparison_specs.append(("Суурь + Бүс нутаг + Боловсрол", base_controls + region_block + education_block))

comparison_rows = []

for label, feat_list in comparison_specs:
    feat_list = list(dict.fromkeys(feat_list))
    feat_list, _dropped = maybe_drop_reference_categories(feat_list)

    if len(feat_list) == 0:
        continue

    X_cmp = df[feat_list].copy()
    X_cmp = add_age_features(X_cmp)
    y_cmp = df[TARGET].astype(int).copy()

    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X_cmp, y_cmp,
        test_size=test_size,
        random_state=random_state,
        stratify=y_cmp
    )

    cmp_pipe = build_model(decomp_model_name)
    cmp_pipe.fit(Xc_train, yc_train)
    yc_pred = cmp_pipe.predict(Xc_test)
    yc_score = get_scores(cmp_pipe, Xc_test)

    row = {
        "загварын_хувилбар": label,
        "ашигласан_хувьсагчид": ", ".join(X_cmp.columns.tolist()),
        "хувьсагчийн_тоо": len(X_cmp.columns),
        "accuracy": accuracy_score(yc_test, yc_pred),
        "precision": precision_score(yc_test, yc_pred, zero_division=0),
        "recall": recall_score(yc_test, yc_pred, zero_division=0),
        "f1": f1_score(yc_test, yc_pred, zero_division=0),
    }

    if yc_score is not None:
        row["roc_auc"] = roc_auc_score(yc_test, yc_score)

    comparison_rows.append(row)

if len(comparison_rows) > 0:
    comparison_df = pd.DataFrame(comparison_rows)

    metric_to_compare = st.selectbox(
        "Бүлгүүдийг дараах үзүүлэлтээр харьцуулах",
        options=["accuracy", "roc_auc", "f1", "precision", "recall"],
        index=1 if "roc_auc" in comparison_df.columns else 0,
        key="metric_to_compare"
    )

    st.subheader("Блокийн харьцуулалтын хүснэгт")
    st.dataframe(
        comparison_df.style.format({
            "accuracy": "{:.3f}",
            "precision": "{:.3f}",
            "recall": "{:.3f}",
            "f1": "{:.3f}",
            "roc_auc": "{:.3f}",
        }),
        use_container_width=True
    )

    fig_grp, ax_grp = plt.subplots()
    ax_grp.bar(comparison_df["загварын_хувилбар"], comparison_df[metric_to_compare])
    ax_grp.set_ylabel(metric_to_compare)
    ax_grp.set_xlabel("Загварын хувилбар")
    ax_grp.set_title(f"Аль хувьсагчийн блок {metric_to_compare}-ийг илүү сайжруулж байна вэ?")
    plt.xticks(rotation=20)
    st.pyplot(fig_grp)

    st.subheader("Тайлбар")
    best_row = comparison_df.sort_values(metric_to_compare, ascending=False).iloc[0]
    st.write(
        f"**{decomp_model_name}** загвараар үнэлэхэд **{metric_to_compare}** үзүүлэлт дээр "
        f"хамгийн сайн хувилбар нь **{best_row['загварын_хувилбар']}** бөгөөд "
        f"утга нь **{best_row[metric_to_compare]:.3f}** байна."
    )

    if "Суурь + Бүс нутаг + Боловсрол" in comparison_df["загварын_хувилбар"].values:
        lookup = comparison_df.set_index("загварын_хувилбар")
        base_val = lookup.loc["Суурь загвар", metric_to_compare] if "Суурь загвар" in lookup.index else np.nan
        reg_val = lookup.loc["Суурь + Бүс нутаг", metric_to_compare] if "Суурь + Бүс нутаг" in lookup.index else np.nan
        edu_val = lookup.loc["Суурь + Боловсрол", metric_to_compare] if "Суурь + Боловсрол" in lookup.index else np.nan
        both_val = lookup.loc["Суурь + Бүс нутаг + Боловсрол", metric_to_compare]

        if pd.notna(base_val):
            st.write(f"Суурь загвар: **{base_val:.3f}**")
        if pd.notna(reg_val):
            st.write(f"Бүс нутгийн хувьсагчдыг нэмэхэд {metric_to_compare} **{reg_val:.3f}** болж өөрчлөгдсөн.")
        if pd.notna(edu_val):
            st.write(f"Боловсролын хувьсагчдыг нэмэхэд {metric_to_compare} **{edu_val:.3f}** болж өөрчлөгдсөн.")
        st.write(f"Хоёуланг нь нэмэхэд **{both_val:.3f}** болсон.")

        if pd.notna(reg_val) and pd.notna(edu_val):
            region_gain = reg_val - base_val if pd.notna(base_val) else np.nan
            education_gain = edu_val - base_val if pd.notna(base_val) else np.nan

            if pd.notna(region_gain) and pd.notna(education_gain):
                if education_gain > region_gain:
                    st.success(
                        f"Энэ үзүүлэлт дээр **боловсрол нь бүс нутгаас илүү таамаглах нэмэлт чадвар өгч байна** "
                        f"({education_gain:.3f} ба {region_gain:.3f})."
                    )
                elif region_gain > education_gain:
                    st.success(
                        f"Энэ үзүүлэлт дээр **бүс нутаг нь боловсролоос илүү таамаглах нэмэлт чадвар өгч байна** "
                        f"({region_gain:.3f} ба {education_gain:.3f})."
                    )
                else:
                    st.info("Энэ үзүүлэлт дээр бүс нутаг ба боловсролын нэмэлт хувь нэмэр ойролцоо байна.")
else:
    st.info("Дор хаяж нэг суурь хувьсагч болон нэг харьцуулах блок сонгож шинжилгээг ажиллуулна уу.")

# -----------------------------
# DOWNLOADS
# -----------------------------
st.header("7) Татаж авах файл")

csv_bytes = results_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Загваруудын хүснэгтийг CSV файлаар татах",
    data=csv_bytes,
    file_name="model_leaderboard.csv",
    mime="text/csv"
)

st.caption(
    "Энэ апп-аа нийтэд хуваалцах вэбсайт болгох бол app файл болон Excel файлаа GitHub-д байршуулж, "
    "дараа нь Streamlit Community Cloud дээр deploy хийж болно."
)