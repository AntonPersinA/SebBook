import numpy as np
import gym
import warnings
import matplotlib.pyplot as plt
import time

np.set_printoptions(precision=4)
warnings.filterwarnings("ignore", category=DeprecationWarning)




env = gym.make("CartPole-v1", render_mode="rgb_array")
print(env.observation_space)
"""
env.observation_space выдает Box(4,)
то есть наблюдаемое пространство состоит из 4 измерений:
1)Местоположение телеги
2)Скорость телеги
3)Угол отклонение палки(дышло)
4)Угловая скорость вершины дышла
"""


print(env.action_space)
"""
Два доступных действия:
толкание влево и вправо
"""

print("START::::::::::::::::::::::::::")
st_time = time.time()
print(env.reset()) # Среда обновляется с нач параметрами
                   # из равномерного распределния [-0.05, 0.05]

def show_render(env):
    plt.imshow(env.render())
    plt.axis('off')
    plt.suptitle("time: " + str(int((time.time() - st_time) * 100)) + " ms")
    plt.show()

show_render(env)
print(env.step(action=0)) #толкаем влево
show_render(env)
print(env.step(action=1)) #толкаем вправо
show_render(env)

"""
Что же возвращает env.step():
1)Массив для нового состояния
2)Награда(в примере выше равна 1.0)
3)Флаг окончания
4)Словарь пайтон со вспомагательной инфрмацией
"""


"""
Эпизод заканчивается когда местоположение телеги превысило 2.4 от начала
Или когда дышло(палка) отклонилось на более чем 12 градусов
"""

















































