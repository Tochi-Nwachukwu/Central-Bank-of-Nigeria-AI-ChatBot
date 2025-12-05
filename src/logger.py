from datetime import datetime


class Logger:

    def __init__(self) -> None:
        current_datetime = datetime.now()
        self.date = current_datetime

    def log(self, component, message):
        print(f"[{self.date}][{component}]- {message}")

    def err(self, component, message):
        print(f"[{self.date}][{component}]- {message}")
