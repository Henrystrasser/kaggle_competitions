#!jupyter nbconvert --to script your_notebook.ipynb
import matplotlib
matplotlib.use("Agg")  # if you use matplotlib

import os
os.environ["NBFORMAT_VALIDATOR"] = "off"
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

import random
import torch

pd.set_option("display.max_colwidth", None)
# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")



!pip install transformers_stream_generator


# Load raw data
train_pre = pd.read_csv('/kaggle/input/map-charting-student-math-misunderstandings/train.csv')
test_pre  = pd.read_csv('/kaggle/input/map-charting-student-math-misunderstandings/test.csv')

N = 8000
N = N if N<len(train_pre) else len(train_pre)
print("N",N,len(train_pre))
random_indices = np.random.choice(train_pre.index, size=N, replace=False)  # no repeats
train = train_pre.loc[random_indices]
train = train.reset_index(drop=True)
print("len train",len(train))
#random_indices = np.random.choice(test_pre.index, size=O, replace=False)  # no repeats
test = test_pre

combined_df = pd.concat([train, test], ignore_index=True)

#print(len(train[0:5].isna()))
print(train.head())


question = "This is part of a regular polygon. How many sides does it have? [Image: A diagram showing an obtuse angle labelled 144 degrees]"
df_subset = train[(train["QuestionText"] == question) & (train["Category"] == "True_Correct")]