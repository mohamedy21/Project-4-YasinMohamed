import csv
from PerceptronLearn import PerceptronLearn

'''
    This file is the main run file for the project. The functions at the bottom just gather data from a csv and then just
    converts all the numbers to floating point numbers. The train and predict functions are called from the main function and printed there.
'''

def main():
    trainer = PerceptronLearn(1, 100)

    print(f"\nFirst Data Set\n")
    first_data = cleanse(gatherData('exampleData.csv'))
    trainer.train(first_data)

    print(f"\nSecond Data Set\n")
    second_data = cleanse(gatherData('dataset1.csv'))
    trainer.train(second_data)

    print(f"\nPredicting Data using weights from second data set\n")
    third_data = cleanse((gatherData('newdata.csv')))
    results = trainer.predict(third_data)
    printResults(third_data, results)



'''
    The first two functions is the starter code that I rearrange into functions so that this file can run as the main file of the project.
    The last function takes the input data and predicted results data and prints it out.
'''

def gatherData(filename:str) -> list:
    with open(filename) as f:
        read = csv.reader(f)
        rows = list(read)
        header = rows[0]
        data = rows[1:]
    return data

def cleanse(data:list) -> list:
    for row in data:
        for i in range(len(row)):
            row[i] = float(row[i])
    return data

'''
printResults
    This function takes in the results from prediction and prints it along side the features and expected output
    
    Args:
        data: List of the data used for prediction
        results: list of the data used for prediction along side the prediction
        
    Returns: None
'''
def printResults(data:list, results:list) -> None:
    correct = 0
    for i in range(len(data)):
        expected = data[i][-1]
        prediction = results[i][1]

        if expected == prediction:
            correct += 1
        print(f"Input Features: {data[i][:-1]}  |  Predicted Output: {prediction}  |  Expected Output:  {expected}")
    acc = (correct / len(data)) * 100
    print(f"\nPrediction Accuracy: {round(acc, 2)}%")


if __name__ == '__main__':
    main()