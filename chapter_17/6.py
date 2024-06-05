import itertools

# Целевое значение
target = 32

# Натуральные степени двойки, которые меньше или равны 32
powers_of_two = [2**i for i in range(1, 6)]  # 2**1, 2**2, ..., 2**5

# Функция для поиска всех комбинаций
def find_combinations(target, powers_of_two):
    result = set()
    for r in range(1, len(powers_of_two) + 1):
        for combo in itertools.combinations_with_replacement(powers_of_two, r):
            product = 1
            for num in combo:
                product *= num
            if product == target:
                result.add(tuple(sorted(combo)))
    return result

# Получение всех уникальных комбинаций
combinations = find_combinations(target, powers_of_two)

# Вывод результата
for combo in combinations:
    print(combo)
