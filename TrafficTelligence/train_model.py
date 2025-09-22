import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

df = pd.read_csv('traffic_volume.csv')

le_weather = LabelEncoder()
df['weather_enc'] = le_weather.fit_transform(df['weather'])
df['hour'] = df['time'].apply(lambda x: int(x.split(':')[0]))

features = ['holiday', 'temp', 'rain', 'snow', 'weather_enc', 'hour']
X = df[features]
y = df['traffic_volume']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(random_state=42, n_estimators=100)
model.fit(X_train, y_train)

with open('model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'le_weather': le_weather}, f)

