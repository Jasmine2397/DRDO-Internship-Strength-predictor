from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)

from xgboost import XGBRegressor


def get_models():

    models = {

        "Linear Regression":

            LinearRegression(),

        "Random Forest":

            RandomForestRegressor(

                n_estimators=300,
                max_depth=8,
                min_samples_split=4,
                min_samples_leaf=2,
                random_state=42

            ),

        "Gradient Boosting":

            GradientBoostingRegressor(

                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=42

            ),

        "Extra Trees":

            ExtraTreesRegressor(

                n_estimators=500,
                max_depth=10,
                min_samples_split=3,
                min_samples_leaf=2,
                random_state=42

            ),

        "XGBoost":

            XGBRegressor(

                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective='reg:squarederror',
                random_state=42

            )

    }

    return models