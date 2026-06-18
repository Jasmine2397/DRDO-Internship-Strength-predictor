import joblib
import pandas as pd

m = joblib.load('models/best_model.pkl')
print(type(m))
print('has predict', hasattr(m, 'predict'))
print('n_outputs_', getattr(m, 'n_outputs_', 'no n_outputs_'))
print('model repr:', m)

s = joblib.load('models/scaler.pkl')
print('scaler type', type(s))
print('feature_names_in_', getattr(s, 'feature_names_in_', None))

sample = pd.DataFrame([{'Temperature (Celsius)':800,'Time (minutes)':60,'B(mm)':20,'D(mm)':15}])
print('sample shape', sample.shape)
print('scaled shape', s.transform(sample).shape)
print('pred', m.predict(s.transform(sample)))
