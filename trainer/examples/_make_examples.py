"""Generates the small example datasets in this folder (run once; outputs are committed)."""
import csv, json

SYS = "You translate questions about the shop database into MongoDB queries. Reply with the query only."
pairs = [
 ("All orders over $500", 'db.orders.find({ total: { $gt: 500 } })'),
 ("Customers from Texas", 'db.customers.find({ state: "TX" })'),
 ("How many products are out of stock?", 'db.products.countDocuments({ stock: 0 })'),
 ("The 10 most expensive products", 'db.products.find().sort({ price: -1 }).limit(10)'),
 ("Orders placed in December 2026", 'db.orders.find({ createdAt: { $gte: ISODate("2026-12-01"), $lt: ISODate("2027-01-01") } })'),
 ("Total revenue by region", 'db.orders.aggregate([{ $group: { _id: "$region", revenue: { $sum: "$total" } } }])'),
 ("Customers who signed up this year", 'db.customers.find({ signupDate: { $gte: ISODate("2026-01-01") } })'),
 ("Products in the electronics category under $100", 'db.products.find({ category: "electronics", price: { $lt: 100 } })'),
 ("Average order value", 'db.orders.aggregate([{ $group: { _id: null, avg: { $avg: "$total" } } }])'),
 ("Orders that are still pending", 'db.orders.find({ status: "pending" })'),
 ("Number of orders per customer", 'db.orders.aggregate([{ $group: { _id: "$customerId", orders: { $sum: 1 } } }])'),
 ("Customers with no email address", 'db.customers.find({ email: { $exists: false } })'),
 ("Products whose name contains 'phone'", 'db.products.find({ name: { $regex: "phone", $options: "i" } })'),
 ("Cancelled orders from last month", 'db.orders.find({ status: "cancelled", createdAt: { $gte: ISODate("2026-11-01"), $lt: ISODate("2026-12-01") } })'),
 ("The 5 customers who spent the most", 'db.orders.aggregate([{ $group: { _id: "$customerId", spent: { $sum: "$total" } } }, { $sort: { spent: -1 } }, { $limit: 5 }])'),
 ("Products with fewer than 10 units left", 'db.products.find({ stock: { $lt: 10 } })'),
 ("Orders shipped to California or Oregon", 'db.orders.find({ shipState: { $in: ["CA", "OR"] } })'),
 ("Count customers by country", 'db.customers.aggregate([{ $group: { _id: "$country", count: { $sum: 1 } } }])'),
 ("Most recent order", 'db.orders.find().sort({ createdAt: -1 }).limit(1)'),
 ("Products priced between $20 and $50", 'db.products.find({ price: { $gte: 20, $lte: 50 } })'),
 ("Orders with more than 3 items", 'db.orders.find({ "items.3": { $exists: true } })'),
 ("Distinct product categories", 'db.products.distinct("category")'),
 ("Customers whose name starts with A", 'db.customers.find({ name: { $regex: "^A" } })'),
 ("Revenue per month in 2026", 'db.orders.aggregate([{ $match: { createdAt: { $gte: ISODate("2026-01-01") } } }, { $group: { _id: { $month: "$createdAt" }, revenue: { $sum: "$total" } } }, { $sort: { _id: 1 } }])'),
 ("Orders paid by credit card", 'db.orders.find({ paymentMethod: "credit_card" })'),
 ("Products never ordered", 'db.products.aggregate([{ $lookup: { from: "orders", localField: "_id", foreignField: "items.productId", as: "o" } }, { $match: { o: { $size: 0 } } }])'),
 ("Customers with more than 5 orders", 'db.orders.aggregate([{ $group: { _id: "$customerId", n: { $sum: 1 } } }, { $match: { n: { $gt: 5 } } }])'),
 ("Largest single order", 'db.orders.find().sort({ total: -1 }).limit(1)'),
 ("Products with a rating of 4.5 or higher", 'db.products.find({ rating: { $gte: 4.5 } })'),
 ("Orders delivered late", 'db.orders.find({ $expr: { $gt: ["$deliveredAt", "$promisedAt"] } })'),
]
with open("nl2mongo_chat.jsonl", "w", encoding="utf-8") as f:
    for q, a in pairs:
        f.write(json.dumps({"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]}) + "\n")
with open("nl2mongo_prompt_completion.jsonl", "w", encoding="utf-8") as f:
    for q, a in pairs:
        f.write(json.dumps({"prompt": q, "completion": a}) + "\n")

sent = [
 ("The delivery was late and the box was crushed.", "negative"), ("Great quality, would buy again!", "positive"),
 ("It works, nothing special.", "neutral"), ("Support never answered my emails.", "negative"),
 ("Arrived a day early and fits perfectly.", "positive"), ("The color is slightly different from the photo.", "neutral"),
 ("Broke after two uses.", "negative"), ("Best purchase I've made this year.", "positive"),
 ("Packaging was fine.", "neutral"), ("Refund took a month, very frustrating.", "negative"),
 ("Exactly as described, thank you!", "positive"), ("Average battery life.", "neutral"),
]
with open("sentiment_instruction.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["instruction", "input", "output"])
    for t, l in sent:
        w.writerow(["Classify the sentiment of this review as positive, negative or neutral.", t, l])
print("ok")
