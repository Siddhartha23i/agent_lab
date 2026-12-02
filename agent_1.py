import json


def load_tasks():
    try:
        with open("tasks.json", "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return []
def save_tasks(tasks):
    with open("tasks.json","w",encoding="utf-8") as file:
        json.dump(tasks, file, indent=2)
        

tasks = load_tasks()

def add_task(tasks,text):
    if text.strip()=="":
        print("Task cannot be empty")
        return
    task={
        "text": text.strip(),
        "done": False
    }

    tasks.append(task)

def list_tasks(tasks):
    if len(tasks)==0:
        print("Tasks are empty")
        return
    for number, task in enumerate(tasks, start=1):
        status= "Done" if task['done'] else "Not done"
        print(f"{number}. {task['text']} - {status}")

def complete_task(tasks,task_number):
    if task_number<1 or task_number>len(tasks):
        print("Task not found")
        return
    tasks[task_number-1]["done"]=True

while True:

    print("1. add task")
    print("2. list tasks")
    print("3. complete task")
    print("4. quit")

    choice = input("choose an option: ")

    if choice == "1":
        user_text = input("enter a task: ")
        add_task(tasks, user_text)
        save_tasks(tasks)
    elif choice == "2":
        list_tasks(tasks)
    elif choice == "3":
        task_number = int(input("which task number? "))
        complete_task(tasks, task_number)
        save_tasks(tasks)
    elif choice == "4":
        print("Thank you")
        break
    else:
        print("Invalid choice")
    
    