## Reorder rate analysis

Insta cart is an on-demand grocery delivery service that allows customers to order groceries from local stores and have them delivered to their doorstep. A few years a go they released a dataset of orders, products and customers. The dataset is a sample of the data that Insta cart collects from its users. 

I'm really interested in marketing and product data science so I felt this would be a great project to learn more about ordering behavior can be used to influence marketing strategy.

## Executive Summary

- Repeat customers make up most orders but order repetition takes time to build as it takes roughly 10 orders but it takes 35 orders for a customer to find their go-to items.

- Shopping follows a strong 7-day morning rhythm: IMost shoppers return every 7 days. Orders concentrate on days 0 and 1 and peak between 9:00 AM and 11:00 AM (peaking at 10:00 AM).
- Categories split into everyday staples vs. variety buys: Fresh staples like dairy & eggs (~75%), produce, beverages, and bakery get reordered constantly, while personal care (<40%) and pantry (~41%) involve much more browsing and variety.
- Cart order reflects shopper intent: Shoppers add their usuals to cart fast before browsing for extras.

## Objectives

- What is the overall reorder rate? (i.e. what percentage of orders are from repeat customers, and how many orders do they typically place?)

- How does the reorder rate vary across different product categories?

- Are there specific days of the week or times of day when customers are more likely to reorder?

- How do reorder rates change as customers place more orders, and how does basket size vary?

- Is there a relationship between the time between orders, cart position, and the likelihood of an item being reordered?

## Dataset
The dataset was initially provided as a set of CSV files that needed to be loaded into a pandas DataFrame. I used the pandas library to load the data and perform initial cleaning and preprocessing steps.

The CSVs:

- orders.csv (3,421,083 rows)
- order_products__prior.csv (32,434,489 rows)
- order_products__train.csv (1,384,617 rows)
- products.csv (49,688 rows)
- aisles.csv (134 rows)
- departments.csv (21 rows)

Orders are tagged and grouped into:

- prior - Every historical order before a customer's final order (order_number 1 through N-1). THese are in order_products__prior.csv table.
- train - The final order (N) for a subset of customers. Their product line items live in order_products__train.csv. These are the next basket (with reordered = 1 for items they bought again)
* test - These were held out for evaluation so I'll exclude them from training and local validation.

My initial thought process was to join these tables together to create a single table that I could use to answer the questions I had. However, I quickly realized that this would not be the most efficient way to handle the data. The `order_products__train` and `order_products__prior` tables are very large, and joining them with the other tables would create a very large DataFrame that would be difficult to work with (the kernel kept crashing lol).

Therefore, I decided to:
* Use the `pandas.merge` function to merge the tables on a need by need basis.
* Optimize the data type (for example convert int64 to int32, int8 etc).
* Sample only 100,000 of the users. (1,658,183 orders, 15,793,382 prior rows, 672,823 train rows)

## Data cleaning & preprocessing
I began by loading the data into pandas DataFrames and performing initial cleaning and preprocessing steps. This included:
- Loading the CSV files into pandas DataFrames.
- Checking for missing values and duplicates.
- Checking the integrity of the joins

There were zero duplicate rows and zero broken foreign keys across all 6 tables. The only missing values are in days_since_prior_order (206,209 rows), which occur 100% on order_number == 1 and 0 times afterward.

## Results

###  What is the overall reorder rate? (i.e. what percentage of orders are from repeat customers?)

94% of orders come from repeat customers while only 6% come from new customers.
![reorder rate](./assets/plots/repeat_customer_orders.png)

MOst of these customers have 1-6 orders followed by 11-20 orders.
![order history](./assets/plots/order_history_per_shopper.png)

### How does the reorder rate vary across different product categories?
Produce, dairy & eggs, beverages, and bakery items get reordered constantly (up to ~75% for dairy eggs), while categories like personal care (<40%) and pantry (~41% despite high volume) involve much more variety.
![reorder rate per category](./assets/plots/departments_order_volume_vs_reorder_rate.png)

### Are there specific days of the week or times of day when customers are more likely to reorder?
Most people shop weekly since the largest gap between orders is 7 days.
![days between orders](./assets/plots/days_between_orders.png)

Orders spike sharply every 7 days (with smaller echoes at 14, 21, and 28 days). Most of those weekly orders land on day of week 0 and 1 (Sunday and Monday), about 44% combined. Then they peak between 9 and 11 AM, especially at 10 AM. Evenings and overnight (6 PM–7 AM) are quiet.
![day of week and time of day](./assets/plots/orders_dow_hr.png)

### How do reorder rates differ between new and repeat customers?
Reorder rates climb fast over a shopper's first ~10 orders as they figure out their staples, then level off around order 35 once most of their basket is made up of familiar items.
![reorder rate vs order number](./assets/plots/repeat_customers_vs_order_number.png)


### What is the typical order size?
Most trips are small top-ups, with a long tail of big stock-ups. A typical repeat order has 5–6 items (median 8, mean ~10), while only about 1% of orders go past 35 items.
![order size distribution](./assets/plots/repeat_order_basket_size.png)

### Is there a relationship between the time between orders and reorder rate?
The longer someone waits between orders, the less they stick to their usuals. Same-day follow-up orders have the highest reorder rate (~75%), dropping at Day 1 (~65%), bouncing back up at Day 7 (~73%), and then steadily sliding down to ~58% by Day 28.

![time between orders vs reorder rate](./assets/plots/recency_bought.png)


### Does cart position influence the probability of an item being reordered?
Items placed at the front of the cart have a higher reorder rate than items placed at the back. A plausible theory for this is that customers tend to add their usual items first.


![position vs reorder rate](./assets/plots/avg_reorder_rate_per_cart_pos.png)

## Recommendations to marketing and product teams

### What marketing & product should do
If I were to give recommendations to the marketing and product teams, here's what I would say:

#### What marketing should do
* Send promotional emails on day 6 evening or day 7 between 7-8am
Marketing team should time reminders to the weekly morning habit. For example, they can send restock push notifications/emails on Day 6 evening or Day 7 at 7–8 AM, right before the 9–11 AM ordering surge (and focus weekly campaign volume on Days 0 and 1).

* Target new users and established users with different offers
Therefore marketing should segment users by their order frequency.

    * Newer users (<10 orders): Send discovery promos, category bundles, and first-time trial discounts while they are still forming staple habits.
    * Established users (10–35+ orders): Shift to low-friction "running low?" restock nudges and replenishment reminders.

* Intervene with win-back reminders between day 7-14
Reorder rates drop off steadily after Day 7, a gentle win-back reminder between Days 7 and 14 can pull weekly shoppers back before they stop buying.

#### What product should do
* Tailot shortcuts to products: Put high-repeat categories (dairy eggs, produce, beverages, bakery) front and center in "Buy It Again" / Quick Reorder widgets. Save cross-sell and discovery carousels for pantry, personal care, and household, where shoppers actually like browsing.
* Make the start of the cart effortless. Since the first few items added to a cart are almost always staples, a one-tap "Start with your usuals" shelf matches how people already build their baskets.
* Use bigger weekend carts for add-ons. On Days 0 and 6, shoppers are already willing to add extra items to their cart, making those trips the best time to suggest complementary add-ons after they've picked up their regulars.


The notebook is available here -> [Customer behavior analysis](./notebooks/cust_behavior_analysis.ipynb)


### Next steps
The next step is to build a reorder prediction model that can predict whether a customer will reorder an item.