import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'services/api_client.dart';
import 'services/sensor_node.dart';

void main() => runApp(const RoadWatchEdgeApp());

class RoadWatchEdgeApp extends StatelessWidget {
  const RoadWatchEdgeApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'RoadWatch Edge Node',
      theme: ThemeData(colorSchemeSeed: const Color(0xFF0B6E7F), useMaterial3: true),
      home: const EdgeHomePage(),
    );
  }
}

class EdgeHomePage extends StatefulWidget {
  const EdgeHomePage({super.key});

  @override
  State<EdgeHomePage> createState() => _EdgeHomePageState();
}

class _EdgeHomePageState extends State<EdgeHomePage> {
  final _urlCtrl = TextEditingController(text: 'https://your-tunnel.trycloudflare.com');
  final _sensor = SensorNode();
  final _picker = ImagePicker();
  String _status = 'Idle — enter Cloudflare Tunnel URL and tap Start Sensors.';
  bool _running = false;

  @override
  void dispose() {
    _sensor.dispose();
    _urlCtrl.dispose();
    super.dispose();
  }

  Future<void> _toggleSensors() async {
    if (_running) {
      _sensor.stop();
      setState(() {
        _running = false;
        _status = 'Sensors stopped.';
      });
    } else {
      _sensor.start();
      setState(() {
        _running = true;
        _status = 'GPS + Z-axis IMU streaming (Welford ddof=1)...';
      });
    }
  }

  Future<void> _captureAndUpload() async {
    final pos = _sensor.position.value;
    if (pos == null) {
      setState(() => _status = 'Waiting for GPS fix (< 20m accuracy)...');
      return;
    }
    final picked = await _picker.pickImage(source: ImageSource.camera, imageQuality: 85);
    if (picked == null) return;
    setState(() => _status = 'Uploading frame to RoadWatch server...');
    try {
      final api = RoadWatchApiClient(baseUrl: _urlCtrl.text);
      final res = await api.uploadHazardImage(
        imageFile: File(picked.path),
        latitude: pos.latitude,
        longitude: pos.longitude,
        heading: pos.heading.isNaN ? 0.0 : pos.heading,
      );
      setState(() => _status = 'Uploaded! Alert status: ${res['alert_status']}');
    } catch (e) {
      setState(() => _status = 'Error: $e');
    }
  }

  Future<void> _flushRoughness() async {
    final pos = _sensor.position.value;
    if (pos == null) {
      setState(() => _status = 'Waiting for GPS fix...');
      return;
    }
    final sigma = _sensor.flushRoughness();
    try {
      final api = RoadWatchApiClient(baseUrl: _urlCtrl.text);
      await api.postRoughness(
        latitude: pos.latitude,
        longitude: pos.longitude,
        roughnessStdZ: sigma,
        speedKmh: _sensor.speedKmh.value,
      );
      setState(() => _status = 'Sent σz = ${sigma.toStringAsFixed(3)} m/s²');
    } catch (e) {
      setState(() => _status = 'Telemetry error: $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('RoadWatch Edge Node')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            TextField(
              controller: _urlCtrl,
              decoration: const InputDecoration(
                labelText: 'Server / Cloudflare Tunnel URL',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 16),
            ValueListenableBuilder<double>(
              valueListenable: _sensor.roughnessSigmaZ,
              builder: (_, sigma, __) => Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Text(
                    'Rolling Z-Axis Roughness (σz): ${sigma.toStringAsFixed(3)} m/s²',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                ),
              ),
            ),
            const SizedBox(height: 12),
            ElevatedButton(
              onPressed: _toggleSensors,
              child: Text(_running ? 'Stop Sensors' : 'Start GPS & IMU Sensors'),
            ),
            const SizedBox(height: 8),
            ElevatedButton(
              onPressed: _captureAndUpload,
              child: const Text('Capture & Upload Road Photo'),
            ),
            const SizedBox(height: 8),
            OutlinedButton(
              onPressed: _flushRoughness,
              child: const Text('Send Roughness Sample'),
            ),
            const SizedBox(height: 16),
            Text(_status),
          ],
        ),
      ),
    );
  }
}
