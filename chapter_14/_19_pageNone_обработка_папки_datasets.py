import os

# Путь к вашей папке с директориями
path = '/home/anton/PycharmProjects/pytorch_test1/datasets/moeimouto-faces/moeimouto-faces'

# Получаем список всех директорий в папке
directories = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]

# Сортируем директории в лексикографическом порядке
directories.sort()

# Переименовываем директории
for i, dir_name in enumerate(directories):
    # Форматируем новое название директории
    new_dir_name = f"{i:03d}_{dir_name.split('_', 1)[1]}"
    # Полный путь к старой директории
    old_path = os.path.join(path, dir_name)
    # Полный путь к новой директории
    new_path = os.path.join(path, new_dir_name)
    # Переименовываем директорию
    os.rename(old_path, new_path)
    print(f"Переименовано: {dir_name} -> {new_dir_name}")