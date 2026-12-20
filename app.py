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
    st.caption('Tip: being late with payments (especially recently) is the strongest warning sign of default.')

st.subheader('1. Client profile')
c1, c2, c3, c4, c5 = st.columns(5)
limit_bal = c1.number_input('Credit limit (NT$)', min_value=10000, max_value=1000000, value=140000, step=10000)
age = c2.number_input('Age (years)', min_value=18, max_value=100, value=35)
sex = c3.selectbox('Sex', ['Male', 'Female'])
education = c4.selectbox('Education', ['Graduate school', 'University', 'High school', 'Others'], index=1)
marriage = c5.selectbox('Marital status', ['Married', 'Single', 'Others'], index=1)

MONTHS = ['September', 'August', 'July', 'June', 'May', 'April']   # index 0 = most recent month (suffix 1)

STATUS_TEXT = {
    -2: 'No card use',
    -1: 'Paid in full',
    0: 'Paid minimum',
    1: '1 month late', 2: '2 months late', 3: '3 months late', 4: '4 months late',
    5: '5 months late', 6: '6 months late', 7: '7 months late', 8: '8 months late',
}

st.subheader('2. Repayment status in each of the last 6 months')
st.caption('Was the client on time or late with the payment? September is the most recent month. '
           '"Paid in full" = cleared the whole bill; "Paid minimum" = paid only the minimum and kept a balance; '
           '"No card use" = nothing was spent that month.')
cols = st.columns(6)
pay = {}
for i, (col, month) in enumerate(zip(cols, MONTHS), start=1):
    pay[f'PAY_{i}'] = col.selectbox(f'{month}', options=list(STATUS_TEXT.keys()), index=2,
                                    format_func=lambda v: STATUS_TEXT[v], key=f'pay{i}')

st.subheader('3. Monthly bill: how much the client owed (NT$)')
st.caption('The amount shown on the credit card statement each month.')
cols = st.columns(6)
bills = {}
for i, (col, month) in enumerate(zip(cols, MONTHS), start=1):
    bills[f'BILL_AMT{i}'] = col.number_input(f'{month}', min_value=-350000, max_value=1700000, value=20000, step=1000, key=f'bill{i}')

st.subheader('4. Monthly payment: how much the client paid (NT$)')
st.caption('The amount the client actually paid toward the card that month. 0 means nothing was paid.')
cols = st.columns(6)
pays = {}
for i, (col, month) in enumerate(zip(cols, MONTHS), start=1):
    pays[f'PAY_AMT{i}'] = col.number_input(f'{month} ', min_value=0, max_value=1700000, value=2000, step=500, key=f'paid{i}')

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
