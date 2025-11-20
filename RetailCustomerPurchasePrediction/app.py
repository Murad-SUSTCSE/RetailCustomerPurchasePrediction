import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from collections import OrderedDict

MODEL_PATH = Path('models/rf_pipeline.joblib')

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run the training cell in the notebook to create it.")
    mdl = joblib.load(MODEL_PATH)
    # Patch OneHotEncoder categories to avoid numpy isnan TypeError on object arrays
    try:
        pre = mdl.named_steps.get('preprocessor', None)
        if pre is not None and hasattr(pre, 'named_transformers_') and 'cat' in pre.named_transformers_:
            cat_pipe = pre.named_transformers_['cat']
            if hasattr(cat_pipe, 'named_steps') and 'onehot' in cat_pipe.named_steps:
                import numpy as np
                import pandas as pd
                ohe = cat_pipe.named_steps['onehot']
                new_cats = []
                changed = False
                for arr in ohe.categories_:
                    if any(pd.isna(arr)):
                        changed = True
                        arr2 = np.array([('__NA__' if pd.isna(x) else x) for x in arr], dtype=object)
                    else:
                        arr2 = arr
                    new_cats.append(arr2)
                if changed:
                    ohe.categories_ = new_cats
    except Exception:
        pass
    return mdl

st.set_page_config(page_title='Revenue Prediction UI', page_icon='🛒', layout='centered')
st.title('Online Shopper Revenue Prediction')
st.caption('Enter session attributes and get the probability the Revenue will be True.')

model = load_model()

def _harmonize_categorical_dtypes(mdl, df: pd.DataFrame) -> pd.DataFrame:
    """Coerce incoming df categorical columns to the dtypes expected by the
    fitted OneHotEncoder categories to avoid numpy isnan TypeError and
    mismatches (e.g., 'True' vs True).
    """
    try:
        pre = mdl.named_steps.get('preprocessor', None)
        if pre is None or not hasattr(pre, 'named_transformers_') or 'cat' not in pre.named_transformers_:
            return df
        cat_pipe = pre.named_transformers_['cat']
        if not hasattr(cat_pipe, 'named_steps') or 'onehot' not in cat_pipe.named_steps:
            return df
        ohe = cat_pipe.named_steps['onehot']
        feature_names = list(getattr(ohe, 'feature_names_in_', []))
        categories = list(getattr(ohe, 'categories_', []))
        if not feature_names or not categories:
            return df
        df = df.copy()
        for i, col in enumerate(feature_names):
            if col not in df.columns:
                continue
            cats_i = categories[i]
            if len(cats_i) == 0:
                continue
            sample = cats_i[0]
            # Coerce by sample dtype
            if isinstance(sample, (np.bool_, bool)):
                df[col] = df[col].apply(lambda v: True if str(v).strip().lower() in ['1','true','t','yes'] else False)
            elif isinstance(sample, (np.integer,)):
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(type(sample))
            elif isinstance(sample, (np.floating, float)):
                df[col] = pd.to_numeric(df[col], errors='coerce').astype(float)
            else:
                df[col] = df[col].astype('object').fillna('__NA__').map(lambda x: str(x))
        return df
    except Exception:
        return df

with st.form('input_form'):
    st.subheader('Session Inputs')
    st.caption('Units and tips: counts are in pages, durations are in seconds, rates are 0–1 fractions. Operating System and Browser are selectable by name (we map them internally to the dataset codes).')

    c1, c2 = st.columns(2)
    with c1:
        Administrative = st.number_input('Administrative', min_value=0, max_value=100, value=2, step=1,
                                         help='Count of administrative pages visited (pages).')
        Informational = st.number_input('Informational', min_value=0, max_value=100, value=0, step=1,
                                        help='Count of informational pages visited (pages).')
        ProductRelated = st.number_input('ProductRelated', min_value=0, max_value=1000, value=30, step=1,
                                         help='Count of product-related pages visited (pages).')
        BounceRates = st.number_input('BounceRates', min_value=0.0, max_value=1.0, value=0.02, step=0.01, format='%.3f',
                                      help='Average bounce rate for the session (0–1 fraction).')
        ExitRates = st.number_input('ExitRates', min_value=0.0, max_value=1.0, value=0.05, step=0.01, format='%.3f',
                                    help='Average exit rate for the session (0–1 fraction).')
        PageValues = st.number_input('PageValues', min_value=0.0, max_value=1000.0, value=5.0, step=0.5, format='%.2f',
                                     help='Page value / monetary score assigned to pages (dataset-derived units).')
        SpecialDay = st.number_input('SpecialDay', min_value=0.0, max_value=1.0, value=0.0, step=0.1, format='%.1f',
                                     help='Closeness to a special day (0–1). Values near 1 are within ~2 weeks of a special day.')
    with c2:
        Administrative_Duration = st.number_input('Administrative_Duration', min_value=0.0, max_value=100000.0, value=60.0, step=5.0,
                                                  help='Total time on administrative pages (seconds).')
        Informational_Duration = st.number_input('Informational_Duration', min_value=0.0, max_value=100000.0, value=0.0, step=5.0,
                                                 help='Total time on informational pages (seconds).')
        ProductRelated_Duration = st.number_input('ProductRelated_Duration', min_value=0.0, max_value=100000.0, value=1000.0, step=10.0,
                                                  help='Total time on product-related pages (seconds).')
        # Friendly OS labels mapped to dataset codes (1–8). The dataset codes are arbitrary; these labels are UI-only.
        OS_OPTIONS = OrderedDict([
            ('Windows', 1),
            ('macOS', 2),
            ('Linux', 3),
            ('Android', 4),
            ('iOS', 5),
            ('ChromeOS', 6),
            ('Other Desktop', 7),
            ('Other Mobile/Tablet', 8),
        ])
        # Default to the option that maps to code 2 (to preserve the previous default behavior)
        default_os_label = next(lbl for lbl, code in OS_OPTIONS.items() if code == 2)
        OperatingSystems_label = st.selectbox('Operating System', list(OS_OPTIONS.keys()), index=list(OS_OPTIONS.keys()).index(default_os_label),
                                              help='Choose the operating system by name; it is mapped internally to the dataset code.')
        # Friendly Browser labels mapped to dataset codes (1–13). UI-only mapping.
        BROWSER_OPTIONS = OrderedDict([
            ('Google Chrome', 1),
            ('Mozilla Firefox', 2),
            ('Apple Safari', 3),
            ('Microsoft Edge', 4),
            ('Internet Explorer', 5),
            ('Opera', 6),
            ('Samsung Internet', 7),
            ('UC Browser', 8),
            ('Brave', 9),
            ('Vivaldi', 10),
            ('Yandex Browser', 11),
            ('Chromium', 12),
            ('Other', 13),
        ])
        default_browser_label = next(lbl for lbl, code in BROWSER_OPTIONS.items() if code == 2)
        Browser_label = st.selectbox('Browser', list(BROWSER_OPTIONS.keys()), index=list(BROWSER_OPTIONS.keys()).index(default_browser_label),
                                     help='Choose the browser by name; it is mapped internally to the dataset code.')
        Region = st.number_input('Region', min_value=1, max_value=9, value=3, step=1,
                                 help='Encoded region ID (1–9).')
        TrafficType = st.number_input('TrafficType', min_value=1, max_value=20, value=2, step=1,
                                      help='Encoded traffic source type ID (1–20).')

    # Month values seen in the dataset typically exclude 'Jan'; use known months to avoid unseen-category drops
    Month = st.selectbox('Month', ['Feb','Mar','Apr','May','June','Jul','Aug','Sep','Oct','Nov','Dec'], index=8,
                         help='Month of the session (categorical).')
    VisitorType = st.selectbox('VisitorType', ['Returning_Visitor','New_Visitor','Other'], index=0,
                               help='Visitor segment based on previous behavior.')
    Weekend = st.checkbox('Weekend', value=False, help='Check if the session occurred on a weekend (Saturday/Sunday).')

    submitted = st.form_submit_button('Predict')

if submitted:
    input_row = pd.DataFrame([{
        'Administrative': Administrative,
        'Administrative_Duration': Administrative_Duration,
        'Informational': Informational,
        'Informational_Duration': Informational_Duration,
        'ProductRelated': ProductRelated,
        'ProductRelated_Duration': ProductRelated_Duration,
        'BounceRates': float(BounceRates),
        'ExitRates': float(ExitRates),
        'PageValues': float(PageValues),
        'SpecialDay': float(SpecialDay),
        'Month': str(Month),
    'OperatingSystems': int(OS_OPTIONS[OperatingSystems_label]),
    'Browser': int(BROWSER_OPTIONS[Browser_label]),
        'Region': int(Region),
        'TrafficType': int(TrafficType),
        'VisitorType': str(VisitorType),
        'Weekend': bool(Weekend),
    }])

    # Replace any missing categorical entries with the sentinel used in patched OHE
    for col in ['Month', 'VisitorType']:
        if col in input_row.columns:
            input_row[col] = input_row[col].astype('object').fillna('__NA__')

    # Harmonize dtypes against the model's encoder expectations
    input_row = _harmonize_categorical_dtypes(model, input_row)

    # Ensure the input dataframe has exactly the expected feature columns in the trained order
    try:
        expected_cols = list(getattr(model, 'feature_names_in_', []))
        if expected_cols:
            # Identify categorical features from the model's encoder to set sensible defaults for missing values
            cat_cols = set()
            pre = model.named_steps.get('preprocessor', None)
            if pre is not None and hasattr(pre, 'named_transformers_') and 'cat' in pre.named_transformers_:
                cat_pipe = pre.named_transformers_['cat']
                if hasattr(cat_pipe, 'named_steps') and 'onehot' in cat_pipe.named_steps:
                    ohe = cat_pipe.named_steps['onehot']
                    for c in getattr(ohe, 'feature_names_in_', []):
                        cat_cols.add(c)
            # Add any missing expected columns with neutral defaults
            for col in expected_cols:
                if col not in input_row.columns:
                    if col in cat_cols:
                        input_row[col] = '__NA__'
                    else:
                        input_row[col] = 0
            input_row = input_row.reindex(columns=expected_cols)
    except Exception:
        pass

    try:
        proba = model.predict_proba(input_row)[0]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        # Diagnostics to help identify dtype/category mismatches
        st.write("Input dtypes:")
        st.write(input_row.dtypes.astype(str))
        try:
            pre = model.named_steps.get('preprocessor', None)
            if pre is not None and hasattr(pre, 'named_transformers_') and 'cat' in pre.named_transformers_:
                cat_pipe = pre.named_transformers_['cat']
                if hasattr(cat_pipe, 'named_steps') and 'onehot' in cat_pipe.named_steps:
                    ohe = cat_pipe.named_steps['onehot']
                    cats = {name: list(vals) for name, vals in zip(ohe.feature_names_in_, ohe.categories_)}
                    st.write("OneHot categories:")
                    st.json(cats)
        except Exception as _:
            pass
        st.stop()

    classes = list(model.classes_)
    # True may be string 'True' or boolean True depending on how y was typed
    true_labels = [True, 'True', 1]
    idx_true = None
    for cand in true_labels:
        if cand in classes:
            idx_true = classes.index(cand)
            break
    if idx_true is None:
        # Assume positive class is at index 1 by convention
        idx_true = 1 if len(classes) > 1 else 0
    pct_true = float(proba[idx_true]) * 100.0
    pred_label = model.predict(input_row)[0]

    st.success('Prediction complete')
    c1, c2 = st.columns(2)
    with c1:
        st.metric('Probability Revenue=True', f"{pct_true:.1f}%")
    with c2:
        st.metric('Predicted Label', str(pred_label))

    with st.expander('Your input (echo)'):
        st.write(input_row)

    with st.expander('Debug: class probabilities'):
        st.write({str(cls): float(p) for cls, p in zip(classes, proba)})
