# Prepaid Churn Radar

This is a small machine learning project that finds phone customers who are likely to leave, and shows what a retention campaign could be worth in rands.

I built it as a student project to learn how churn prediction works. It is not made by Cell C and it is not connected to Cell C.

## What it does

- Predicts which customers will leave (this is called churn).
- Tests one idea: does the quality of the phone network help predict churn?
- Gives a simple app where you choose how many customers to contact and see the possible gain in rands.

## The idea in simple words

I trained two models and then joined them.

1. The customer model looks at the plan, bills, usage, handset and household details.
2. The network model looks at dropped, blocked and unanswered calls.
3. A small third model takes the two scores and gives one final churn risk.

To keep the test fair, the scores that go into the third model come from customers the first two models had not seen during training.

I also trained one big model on all the columns together. This is my comparison. If the two-model setup cannot beat it, then the extra work is not worth it.

## What I found

I tested on 10,210 customers that the models never saw while learning.

| Model | AUC | Churners found in the riskiest 10% |
|---|---|---|
| Customer model | 0.670 | 19.0% |
| Network model | 0.547 | 13.2% |
| Two models joined | 0.671 | 19.2% |
| One big model | 0.670 | 18.9% |

AUC is a score from 0.5 (pure guessing) to 1.0 (perfect).

What I take from this:

- The customer model works a bit. If you contact the riskiest 10% of customers, you reach about 19% of all the people who leave. That is 1.9 times better than picking customers at random.
- The network model on its own is weak. It is close to guessing.
- Joining the two models did not help. The gap between 0.671 and 0.670 is too small to matter, and the one big model did just as well. I expected the network data to help more than it did.
- Bad service does go with more churn, though. Customers with the worst share of dropped or blocked calls left 31.1% of the time. Customers with the best share left 26.5% of the time. The effect is small but it is real. I used the share of calls that failed (a rate), because raw counts mostly show who calls a lot.
- I removed three columns about calls to the retention team, because those happen after a customer has already decided to leave. Keeping them changed the AUC from 0.670 to 0.672, so I lost almost nothing by removing them.

## Data

I used the Cell2Cell dataset from Kaggle:
kaggle.com/datasets/jpacse/datasets-for-churn-telecom

I did not put the data in this repo. Please download it yourself and check the licence on the Kaggle page.

- Use `cell2celltrain.csv`. It has 51,047 customers and the churn answer.
- I did not use `cell2cellholdout.csv`, because the churn column in it is empty.

The data looks like it comes from a US telecom company (it has a column called NonUSTravel). I do not know how old it is. Treat the patterns as an example, not as a fact about South Africa today.

## How to run it

You need Python 3.9 or newer.

1. Install the libraries:

```
pip install -r requirements.txt
```

2. Put `cell2celltrain.csv` in the same folder as the code.

3. Train the models (takes about 15 seconds):

```
python churn_model.py cell2celltrain.csv
```

4. Start the app:

```
streamlit run app.py
```

## The files

- `churn_model.py` trains the models, tests them and saves the results.
- `app.py` is the Streamlit app.
- `requirements.txt` lists the libraries.
- `results.csv` and `results.png` show how the models scored.
- `scored_customers.csv` has a churn risk for each test customer. The app reads this file.
- `churn_models.joblib` has the saved models.

The last four files are created when you run `churn_model.py`.

## How the app works

On the left side you can change these settings:

- The share of customers to contact.
- Monthly revenue per customer. The default is R71, which is close to what Cell C reported for its prepaid customers in 2026. Please check the latest figure before you rely on it.
- The cost of one retention offer. The default of R30 is an example I made up.
- The offer success rate. The default of 20% is also an example I made up.
- How many months of revenue you keep for each customer you save.

The app sorts the customers by churn risk and takes the top group. It counts how many of them really left, then works out how many you might save, the revenue you keep, the cost of the campaign and the net gain. It also shows what would happen if you contacted the same number of customers at random, so you can see what the model adds. You can download the contact list as a CSV file.

The money numbers depend completely on the example settings. They are not a forecast.

## Limits

- This is not South African data and it is not Cell C data.
- The network columns only cover voice calls. Most people now use mobile data much more than voice. A real project would need data quality numbers such as speed and delay.
- An AUC of 0.67 is modest. This dataset is hard to predict.
- I used one train and test split. A different split could move the numbers a little.
- The rand figures use example inputs.

## What I would do next

- Add mobile data quality and area-level data, for example the open speed data from Ookla.
- Try other models and settings.
- Explain each customer's score, for example with SHAP.
- Put the app online with Streamlit Community Cloud.

## About me

Built by Mandla, a BSc IT student at Richfield (second year completed).
