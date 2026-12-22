import 'dart:async';
import 'package:flutter/foundation.dart';
import 'package:geolocator/geolocator.dart';
import 'package:sensors_plus/sensors_plus.dart';
import 'welford_buffer.dart';

/// Streams high-accuracy GPS coordinates and gravity-removed Z-axis linear
/// acceleration to compute RoadWatch AI's rolling roughness index.
class SensorNode {
  final WelfordRingBuffer _zBuffer = WelfordRingBuffer(capacity: 200);
  StreamSubscription<UserAccelerometerEvent>? _accelSub;
  StreamSubscription<Position>? _gpsSub;

  final ValueNotifier<Position?> position = ValueNotifier<Position?>(null);
  final ValueNotifier<double> roughnessSigmaZ = ValueNotifier<double>(0.0);
  final ValueNotifier<double> speedKmh = ValueNotifier<double>(0.0);

  void start() {
    stop();
    int lastUiMs = 0;
    _accelSub = userAccelerometerEventStream().listen((UserAccelerometerEvent e) {
      _zBuffer.add(e.z);
      final int now = DateTime.now().millisecondsSinceEpoch;
      if (now - lastUiMs >= 200) {
        lastUiMs = now;
        roughnessSigmaZ.value = _zBuffer.sampleStdDev();
      }
    });

    const settings = LocationSettings(
      accuracy: LocationAccuracy.bestForNavigation,
      distanceFilter: 2,
    );
    _gpsSub = Geolocator.getPositionStream(locationSettings: settings).listen((Position pos) {
      if (pos.accuracy > 20.0) return;
      position.value = pos;
      speedKmh.value = pos.speed > 0 ? pos.speed * 3.6 : 0.0;
    });
  }

  double flushRoughness() {
    final double sigma = _zBuffer.popSampleStdDevAndClear();
    roughnessSigmaZ.value = 0.0;
    return sigma;
  }

  void stop() {
    _accelSub?.cancel();
    _accelSub = null;
    _gpsSub?.cancel();
    _gpsSub = null;
    _zBuffer.clear();
  }

  void dispose() {
    stop();
    position.dispose();
    roughnessSigmaZ.dispose();
    speedKmh.dispose();
  }
}
