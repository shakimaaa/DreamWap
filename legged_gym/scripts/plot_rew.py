import mmap
import struct
import queue
import threading
import time
import posix_ipc
import mmap
import struct
import threading
import time
from PIL import ImageGrab
import io
class RealTimeDataSender:
    def __init__(self, name_dirc, max_length=100):
        self.name_dirc = name_dirc
        self.max_length = max_length

        # 初始化队列用于线程间通信
        self.data_queue = queue.Queue()

        # 获取字典中的所有键（图的名称）
        self.data_keys = list(self.name_dirc.keys())
        self.data = {key: [0] * max_length for key in self.data_keys}

        # 创建共享内存
        self.shared_memory_name = "/PythonSharedMemory2cpp"
        element_count = len(self.data_keys)
        element_size = 40  # 32 字节名字 + 8 字节 double
        header_size = 4  # 用来存储元素总数
        self.memory_size = element_count * element_size + header_size
        self.memory = posix_ipc.SharedMemory(self.shared_memory_name, posix_ipc.O_CREAT, size=self.memory_size)
        self.mapfile = mmap.mmap(self.memory.fd, self.memory_size)
        self.mapfile.seek(0)
        self.mapfile.write(b'\x00' * self.memory_size)

        # 创建信号量
        self.semaphore_name = "/PythonSemaphore2cpp"
        self.semaphore = posix_ipc.Semaphore(self.semaphore_name, posix_ipc.O_CREAT, initial_value=1)
        self.semaphore.release()
    def send_data_to_shared_memory(self):
        while True:
            if not self.data_queue.empty():
                data = self.data_queue.get()

                # 等待信号量
                self.semaphore.acquire()

                # 清空共享内存
                self.mapfile.seek(0)
                self.mapfile.write(b'\x00' * self.memory_size)

                # 写入元素总数
                element_count = len(data)
                self.mapfile.seek(0)
                self.mapfile.write(struct.pack('i', element_count))

                # 写入每个元素的名字和数值
                for i, (name, value) in enumerate(data.items()):
                    name_bytes = name.encode('utf-8').ljust(32, b'\x00')
                    value_bytes = struct.pack('d', value)
                    self.mapfile.seek(4 + i * 40)
                    self.mapfile.write(name_bytes + value_bytes)

                # 释放信号量
                self.semaphore.release()

                print("Data sent to shared memory:", data)

            time.sleep(0.1)  # 轮询等待

    def start(self):
        # 启动发送线程
        sender_thread = threading.Thread(target=self.send_data_to_shared_memory)
        sender_thread.start()
def run_sender(data_queue):
    sender = RealTimeDataSender(data_queue.get(), max_length=100)
    sender.data_queue = data_queue
    sender.start()