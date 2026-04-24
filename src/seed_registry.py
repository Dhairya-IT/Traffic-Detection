from src.database import TrafficDB


SAMPLE_REGISTRY = [
    {
        "plate_number": "MH12AB1234",
        "owner_name": "Amit Sharma",
        "model_name": "Honda City",
        "vehicle_color": "white",
        "vehicle_serial_no": "HON-CITY-0001",
    },
    {
        "plate_number": "DL8CAF9090",
        "owner_name": "Priya Verma",
        "model_name": "Hyundai Creta",
        "vehicle_color": "gray",
        "vehicle_serial_no": "HYU-CRETA-0045",
    },
    {
        "plate_number": "KA01MN5566",
        "owner_name": "Rahul Nair",
        "model_name": "Tata Nexon",
        "vehicle_color": "blue",
        "vehicle_serial_no": "TAT-NEXON-1010",
    },
]


def main() -> None:
    db = TrafficDB("data/traffic_enforcement.db")
    for item in SAMPLE_REGISTRY:
        db.upsert_vehicle_registry(
            plate_number=item["plate_number"],
            owner_name=item["owner_name"],
            model_name=item["model_name"],
            vehicle_color=item["vehicle_color"],
            vehicle_serial_no=item["vehicle_serial_no"],
        )
    print("Seeded sample vehicle registry records.")


if __name__ == "__main__":
    main()
