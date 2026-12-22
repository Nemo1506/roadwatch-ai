import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;

/// HTTP client targeting the RoadWatch AI FastAPI server (direct LAN or Cloudflare Tunnel URL).
class RoadWatchApiClient {
  final String baseUrl;

  RoadWatchApiClient({required String baseUrl})
      : baseUrl = baseUrl.trim().replaceAll(RegExp(r'/+$'), '');

  Future<bool> ping() async {
    final resp = await http
        .get(Uri.parse('$baseUrl/api/edge/ping'))
        .timeout(const Duration(seconds: 8));
    return resp.statusCode == 200;
  }

  Future<Map<String, dynamic>> uploadHazardImage({
    required File imageFile,
    required double latitude,
    required double longitude,
    required double heading,
    String reporterLabel = 'flutter-edge-node',
    String note = '',
  }) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/api/analyze'));
    req.fields['latitude'] = latitude.toString();
    req.fields['longitude'] = longitude.toString();
    req.fields['heading'] = heading.toString();
    req.fields['reporter_label'] = reporterLabel;
    req.fields['note'] = note;
    req.files.add(await http.MultipartFile.fromPath('image', imageFile.path));

    final streamed = await req.send().timeout(const Duration(seconds: 25));
    final body = await streamed.stream.bytesToString();
    if (streamed.statusCode >= 400) {
      throw HttpException('Upload failed (${streamed.statusCode}): $body');
    }
    return jsonDecode(body) as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> postRoughness({
    required double latitude,
    required double longitude,
    required double roughnessStdZ,
    required double speedKmh,
    String sessionId = 'mobile-patrol',
  }) async {
    final resp = await http
        .post(
          Uri.parse('$baseUrl/api/telemetry'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({
            'latitude': latitude,
            'longitude': longitude,
            'roughness_override': roughnessStdZ,
            'speed_kmh': speedKmh,
            'session_id': sessionId,
            'device_label': 'flutter-edge-node',
          }),
        )
        .timeout(const Duration(seconds: 10));
    if (resp.statusCode >= 400) {
      throw HttpException('Telemetry failed (${resp.statusCode}): ${resp.body}');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }
}
