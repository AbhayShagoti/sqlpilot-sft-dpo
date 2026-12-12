"""Exercise completion throughput on a running SQLPilot server."""

from locust import HttpUser, between, task


class SQLPilotUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def completion(self):
        self.client.post(
            "/v1/chat/completions",
            json={
                "model": "sqlpilot",
                "db_id": "concert_singer",
                "messages": [
                    {"role": "user", "content": "How many singers are there?"}
                ],
            },
        )
