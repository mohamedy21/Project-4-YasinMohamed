import csv

with open('exampleData.csv') as f:
    read = csv.reader(f)
    rows = list(read)
    header = rows[0]
    data = rows[1:]

for row in data:
    for i in range(len(row)):
        row[i] = float(row[i])
print(data)