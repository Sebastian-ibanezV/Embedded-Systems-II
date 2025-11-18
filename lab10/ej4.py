import pandas as pd

# example data
data = {
    "Student Name": ["Ana", "Luis", "María", "Pedro"],
    "Student Age": [20, 19, 21, 22],
    "No. of Lab completed": [8, 6, 4, 9],
    "Average score": [85, 72, 48, 91],
}

#create dataframe
df = pd.DataFrame(data)

#Save excel
EXCEL_FILE = "students.xlsx"
df.to_excel(EXCEL_FILE, index=False)

print(f"Excel generated: {EXCEL_FILE}")
print("\nGenerated content:")
print(df)

# Read again
df_loaded = pd.read_excel(EXCEL_FILE)

print("\nDAta frame read:")
print(df_loaded)

def format_student(row):
    name = row["Student Name"]
    age = row["Student Age"]
    labs = row["No. of Lab completed"]
    avg = row["Average score"]
    return f"Student: {name}, Age: {age}, Labs: {labs}, Average score: {avg}"

formatted_info = df_loaded.apply(format_student, axis=1)

print("\nInformation format:")
for line in formatted_info:
    print(line)
