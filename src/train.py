from sklearn.linear_model import LinearRegression
from catboost import CatBoostRegressor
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
                random_state=42,
                n_jobs=-1

            ),

        "CatBoost":

            CatBoostRegressor(

                iterations=1500,
                depth=8,
                learning_rate=0.03,
                loss_function="RMSE",
                random_state=42,
                verbose=False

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
                random_state=42,
                n_jobs=-1

            ),

        "XGBoost":

            XGBRegressor(

                n_estimators=1000,
                max_depth=6,
                learning_rate=0.03,

                subsample=0.85,
                colsample_bytree=0.85,

                min_child_weight=3,
                gamma=0.1,

                reg_alpha=0.1,
                reg_lambda=2.0,

                objective="reg:squarederror",

                tree_method="hist",

                random_state=42,
                n_jobs=-1,

                enable_categorical=False

            )

    }

    return models