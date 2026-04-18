from twilio.rest import Client


class SOSAgent:

    def __init__(self):
        # 🔥 Replace with your Twilio credentials
        self.account_sid = "YOUR_ACCOUNT_SID"
        self.auth_token = "YOUR_AUTH_TOKEN"

        self.client = Client(self.account_sid, self.auth_token)

        self.from_number = "+1XXXXXXXXXX"   # Twilio number
        self.to_number = "+919384707087"    # YOUR number

    def send_sos(self, message):

        try:
            self.client.messages.create(
                body=message,
                from_=self.from_number,
                to=self.to_number
            )
            print("🚨 SOS SENT")

        except Exception as e:
            print("❌ SOS ERROR:", e)