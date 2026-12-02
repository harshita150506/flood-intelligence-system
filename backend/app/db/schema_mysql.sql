-- MySQL 8.0+ Schema for Godavari Flood Intelligence System
-- Demonstrates relational integrity, idempotent telemetry ingestion, and composite time-series indexing.

CREATE TABLE IF NOT EXISTS stations (
    station_id VARCHAR(64) PRIMARY KEY,
    station_name VARCHAR(128) NOT NULL,
    basin_name VARCHAR(128) NOT NULL,
    low_threshold_m DOUBLE NOT NULL DEFAULT 18.0,
    moderate_threshold_m DOUBLE NOT NULL DEFAULT 20.0,
    high_threshold_m DOUBLE NOT NULL DEFAULT 22.0,
    critical_threshold_m DOUBLE NOT NULL DEFAULT 25.0,
    created_at VARCHAR(32) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS telemetry_readings (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL,
    recorded_at VARCHAR(32) NOT NULL,
    water_level_m DOUBLE NOT NULL,
    source VARCHAR(32) NOT NULL DEFAULT 'cwc_historical',
    UNIQUE KEY uq_station_recorded_at (station_id, recorded_at),
    INDEX idx_telemetry_station_time (station_id, recorded_at),
    CONSTRAINT fk_telemetry_station
        FOREIGN KEY (station_id) REFERENCES stations(station_id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS prediction_audit_logs (
    id VARCHAR(16) PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL,
    mode VARCHAR(32) NOT NULL,
    scenario_id VARCHAR(32) NULL,
    reference_timestamp VARCHAR(32) NOT NULL,
    current_water_level DOUBLE NOT NULL,
    predicted_water_level_1h DOUBLE NOT NULL,
    predicted_water_level_3h DOUBLE NOT NULL,
    expected_change_1h DOUBLE NOT NULL,
    expected_change_3h DOUBLE NOT NULL,
    water_level_trend VARCHAR(32) NOT NULL,
    flood_risk_level VARCHAR(16) NOT NULL,
    inference_ms DOUBLE NOT NULL,
    created_at VARCHAR(32) NOT NULL,
    INDEX idx_audit_station_created (station_id, created_at),
    CONSTRAINT fk_audit_station
        FOREIGN KEY (station_id) REFERENCES stations(station_id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS flood_alerts (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    prediction_id VARCHAR(16) NOT NULL,
    station_id VARCHAR(64) NOT NULL,
    risk_level VARCHAR(16) NOT NULL,
    alert_status VARCHAR(64) NOT NULL,
    peak_projected_level DOUBLE NOT NULL,
    acknowledged TINYINT(1) NOT NULL DEFAULT 0,
    acknowledged_at VARCHAR(32) NULL,
    created_at VARCHAR(32) NOT NULL,
    INDEX idx_alerts_station_ack (station_id, acknowledged, created_at),
    CONSTRAINT fk_alert_prediction
        FOREIGN KEY (prediction_id) REFERENCES prediction_audit_logs(id)
        ON DELETE CASCADE,
    CONSTRAINT fk_alert_station
        FOREIGN KEY (station_id) REFERENCES stations(station_id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
