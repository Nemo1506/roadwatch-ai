import 'dart:collection';
import 'dart:math';

/// Numerically stable rolling window computing Z-axis acceleration
/// sample standard deviation (ddof = 1) using Welford's online algorithm.
class WelfordRingBuffer {
  final int capacity;
  final Queue<double> _window = Queue<double>();

  WelfordRingBuffer({this.capacity = 200}) {
    if (capacity < 2) {
      throw ArgumentError('capacity must be >= 2');
    }
  }

  void add(double value) {
    if (!value.isFinite) return;
    if (_window.length == capacity) {
      _window.removeFirst();
    }
    _window.addLast(value);
  }

  int get length => _window.length;

  /// Computes sample standard deviation (ddof = 1).
  double sampleStdDev() {
    final int n = _window.length;
    if (n < 2) return 0.0;

    int count = 0;
    double mean = 0.0;
    double m2 = 0.0;
    for (final double x in _window) {
      count++;
      final double delta = x - mean;
      mean += delta / count;
      final double delta2 = x - mean;
      m2 += delta * delta2;
    }
    final double variance = m2 / (count - 1);
    return variance <= 0.0 || variance.isNaN ? 0.0 : sqrt(variance);
  }

  double popSampleStdDevAndClear() {
    final double sigma = sampleStdDev();
    _window.clear();
    return sigma;
  }

  void clear() => _window.clear();
}
