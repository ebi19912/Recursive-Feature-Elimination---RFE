import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression

# بارگذاری داده‌ها
diabetes = load_diabetes()
X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = pd.Series(diabetes.target)

# مدل رگرسیون خطی را می‌سازیم
model = LinearRegression()

# RFE را با مدل و تعداد مورد نظر ویژگی‌ها می‌سازیم (در اینجا 3 ویژگی انتخاب می‌شوند)
rfe = RFE(estimator=model, n_features_to_select=3)

# RFE را بر روی داده‌ها اعمال می‌کنیم
rfe.fit(X, y)

# ویژگی‌های انتخاب شده را چاپ می‌کنیم
selected_features = X.columns[rfe.support_]
print('Selected features:', selected_features)
