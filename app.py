import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title='Credit Card Default Predictor', page_icon='💳', layout='wide')


@st.cache_resource
def load_model():
    return joblib.load('model.pkl')


model = load_model()

BILL = [f'BILL_AMT{i}' for i in range(1, 7)]
PAYA = [f'PAY_AMT{i}' for i in range(1, 7)]
DELAY = [f'PAY_{i}' for i in range(1, 7)]


def add_features(d):
    """Same engineered features that were used when the model was trained."""
    d = d.copy()
    d['AVG_BILL'] = d[BILL].mean(axis=1)
    d['TOTAL_PAID'] = d[PAYA].sum(axis=1)
    d['UTILISATION'] = d['AVG_BILL'] / d['LIMIT_BAL']
    d['PAY_RATIO'] = d['TOTAL_PAID'] / (d[BILL].sum(axis=1).abs() + 1)
    d['MAX_DELAY'] = d[DELAY].max(axis=1)
    return d


st.title('💳 Credit Card Default Predictor')
st.write('Predicts whether a credit card client will **default on their payment next month** '
         '(Taiwan credit card clients, UCI). Enter the client details below and press **Predict**.')

with st.sidebar:
    st.header('About')
    st.write('Model: tuned Gradient Boosting pipeline (preprocessing + model).')
    st.write('Test ROC-AUC ≈ 0.78. Amounts are in NT$ (New Taiwan dollars).')
    st.caption('Repayment status: -2 = no consumption, -1 = paid in full, 0 = revolving credit, '
               '1-8 = months of payment delay.')

st.subheader('1. Client profile')
c1, c2, c3, c4, c5 = st.columns(5)
limit_bal = c1.number_input('Credit limit (NT$)', min_value=10000, max_value=1000000, value=140000, step=10000)
age = c2.number_input('Age (years)', min_value=18, max_value=100, value=35)
sex = c3.selectbox('Sex', ['Male', 'Female'])
education = c4.selectbox('Education', ['Graduate school', 'University', 'High school', 'Others'], index=1)
marriage = c5.selectbox('Marital status', ['Married', 'Single', 'Others'], index=1)

st.subheader('2. Repayment status (last 6 months)')
st.caption('PAY_1 = most recent month (September), PAY_6 = oldest (April).')
cols = st.columns(6)
pay = {}
for i, col in enumerate(cols, start=1):
    pay[f'PAY_{i}'] = col.slider(f'PAY_{i}', min_value=-2, max_value=8, value=0)

st.subheader('3. Bill amounts (NT$)')
cols = st.columns(6)
bills = {}
for i, col in enumerate(cols, start=1):
    bills[f'BILL_AMT{i}'] = col.number_input(f'BILL_AMT{i}', min_value=-350000, max_value=1700000, value=20000, step=1000)

st.subheader('4. Previous payment amounts (NT$)')
cols = st.columns(6)
pays = {}
for i, col in enumerate(cols, start=1):
    pays[f'PAY_AMT{i}'] = col.number_input(f'PAY_AMT{i}', min_value=0, max_value=1700000, value=2000, step=500)

if st.button('Predict', type='primary'):
    # --- basic input validation ---
    errors = []
    if limit_bal <= 0:
        errors.append('Credit limit must be greater than zero.')
    if age < 18:
        errors.append('Client must be at least 18 years old.')
    if max(bills.values()) > 3 * limit_bal:
        st.warning('A bill amount is more than 3x the credit limit. This is unusual, so the prediction may be less reliable.')
    if errors:
        for e in errors:
            st.error(e)
    else:
        try:
            row = {'LIMIT_BAL': limit_bal, 'SEX': sex, 'EDUCATION': education, 'MARRIAGE': marriage, 'AGE': age}
            row.update(pay); row.update(bills); row.update(pays)
            X_new = add_features(pd.DataFrame([row]))
            pred = int(model.predict(X_new)[0])
            proba = float(model.predict_proba(X_new)[0, 1])
            if pred == 1:
                st.error(f'⚠️ Prediction: **WILL DEFAULT** next month  (probability of default: {proba:.1%})')
            else:
                st.success(f'✅ Prediction: **WILL NOT DEFAULT** next month  (probability of default: {proba:.1%})')
            st.progress(min(max(proba, 0.0), 1.0), text=f'Default risk: {proba:.1%}')
            st.caption(f'Probability of no default: {1 - proba:.1%}')
        except Exception as ex:
            st.error('Sorry, something went wrong while making the prediction. Please check the values and try again.')
            st.caption(f'Details: {ex}')
