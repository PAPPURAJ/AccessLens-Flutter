import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:flutter_vision/flutter_vision.dart';
import 'package:image_picker/image_picker.dart';
import 'dart:io';
import 'dart:typed_data';

late List<CameraDescription> cameras;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    cameras = await availableCameras();
  } catch (e) {
    cameras = [];
  }
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'AccessLens Hybrid',
      theme: ThemeData(
        primarySwatch: Colors.blue,
        useMaterial3: true,
      ),
      home: const HomeScreen(),
    );
  }
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  late FlutterVision vision;
  bool isLoaded = false;
  int _currentIndex = 0; // 0: Camera, 1: Gallery

  @override
  void initState() {
    super.initState();
    vision = FlutterVision();
    loadYoloModel();
  }

  Future<void> loadYoloModel() async {
    await vision.loadYoloModel(
      labels: 'assets/labels.txt',
      modelPath: 'assets/best_remote_fix_float32.tflite',
      modelVersion: "yolov8",
      quantization: false,
      numThreads: 2,
      useGpu: false,
    );
    setState(() {
      isLoaded = true;
    });
  }

  @override
  void dispose() {
    vision.closeYoloModel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!isLoaded) {
      return const Scaffold(
        body: Center(child: CircularProgressIndicator()),
      );
    }

    return Scaffold(
      appBar: AppBar(
        title: Text(_currentIndex == 0 ? 'Live Camera' : 'Gallery Picker'),
      ),
      body: IndexedStack(
        index: _currentIndex,
        children: [
          CameraView(vision: vision),
          GalleryView(vision: vision),
        ],
      ),
      bottomNavigationBar: BottomNavigationBar(
        currentIndex: _currentIndex,
        onTap: (index) {
          setState(() {
            _currentIndex = index;
          });
        },
        items: const [
          BottomNavigationBarItem(
            icon: Icon(Icons.camera_alt),
            label: 'Camera',
          ),
          BottomNavigationBarItem(
            icon: Icon(Icons.photo_library),
            label: 'Gallery',
          ),
        ],
      ),
    );
  }
}

class CameraView extends StatefulWidget {
  final FlutterVision vision;
  const CameraView({super.key, required this.vision});

  @override
  State<CameraView> createState() => _CameraViewState();
}

class _CameraViewState extends State<CameraView> {
  CameraController? controller;
  List<Map<String, dynamic>> yoloResults = [];
  CameraImage? cameraImage;
  bool isDetecting = false;
  double confidenceThreshold = 0.5; // Default 50% sensitivity

  @override
  void initState() {
    super.initState();
    if (cameras.isNotEmpty) {
      initCamera();
    }
  }

  initCamera() async {
    controller = CameraController(cameras[0], ResolutionPreset.medium);
    await controller!.initialize();
    if (mounted) {
      setState(() {});
      startImageStream();
    }
  }

  Future<void> startImageStream() async {
    if (controller == null || !controller!.value.isInitialized) return;
    
    await controller!.startImageStream((image) async {
      if (isDetecting) return;
      isDetecting = true;
      cameraImage = image;
      
      // Invert logic: High Slider Value (1.0) = Low Threshold (0.01) = High Sensitivity
      // Low Slider Value (0.0) = High Threshold (0.99) = Low Sensitivity
      double threshold = (1.0 - confidenceThreshold).clamp(0.01, 0.99);

      final result = await widget.vision.yoloOnFrame(
        bytesList: image.planes.map((plane) => plane.bytes).toList(),
        imageHeight: image.height,
        imageWidth: image.width,
        iouThreshold: 0.4,
        confThreshold: threshold,
        classThreshold: threshold,
      );
      
      if (mounted) {
        setState(() {
          yoloResults = result;
          isDetecting = false;
        });
      }
    });
  }

  @override
  void dispose() {
    controller?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (controller == null || !controller!.value.isInitialized) {
      return const Center(child: Text("Camera not available"));
    }

    return Stack(
      fit: StackFit.expand,
      children: [
        CameraPreview(controller!),
        ...displayBoxesAroundRecognizedObjects(MediaQuery.of(context).size),
        Positioned(
          bottom: 20,
          left: 20,
          right: 20,
          child: Column(
            children: [
              Text(
                "Sensitivity: ${(confidenceThreshold * 100).toInt()}%",
                style: const TextStyle(
                  color: Colors.white,
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  shadows: [Shadow(color: Colors.black, blurRadius: 4)],
                ),
              ),
              Slider(
                value: confidenceThreshold,
                min: 0.0,
                max: 1.0,
                divisions: 20,
                label: "${(confidenceThreshold * 100).toInt()}%",
                activeColor: Colors.blueAccent,
                inactiveColor: Colors.white54,
                onChanged: (value) {
                  setState(() {
                    confidenceThreshold = value;
                  });
                },
              ),
            ],
          ),
        ),
      ],
    );
  }

  List<Widget> displayBoxesAroundRecognizedObjects(Size screen) {
    if (yoloResults.isEmpty || cameraImage == null) return [];

    // Android camera image is usually landscape (e.g., 720x480).
    // We rotate it 90 degrees for portrait mode, so logical size becomes 480x720.
    double imageWidth = cameraImage!.height.toDouble(); 
    double imageHeight = cameraImage!.width.toDouble(); 

    // Calculate scale to fit the screen (BoxFit.cover behavior)
    double scaleX = screen.width / imageWidth;
    double scaleY = screen.height / imageHeight;
    double scale = scaleX > scaleY ? scaleX : scaleY;

    // Calculate offsets to center the image
    double offsetX = (screen.width - imageWidth * scale) / 2;
    double offsetY = (screen.height - imageHeight * scale) / 2;

    List<Widget> widgets = [];

    for (var result in yoloResults) {
      final box = result["box"];
      
      // Transform coordinates
      double left = box[0] * scale + offsetX;
      double top = box[1] * scale + offsetY;
      double width = (box[2] - box[0]) * scale;
      double height = (box[3] - box[1]) * scale;
      
      String tag = result['tag'];
      Color color = Colors.primaries[tag.hashCode % Colors.primaries.length];

      // 1. The Bounding Box
      widgets.add(
        Positioned(
          left: left,
          top: top,
          width: width,
          height: height,
          child: Container(
            decoration: BoxDecoration(
              borderRadius: const BorderRadius.all(Radius.circular(8.0)),
              border: Border.all(color: color, width: 3.0),
            ),
          ),
        ),
      );

      // 2. The Label (Horizontal, above the box)
      widgets.add(
        Positioned(
          left: left,
          top: top - 24, // Position above the box
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
            decoration: BoxDecoration(
              color: color,
              borderRadius: const BorderRadius.all(Radius.circular(4.0)),
            ),
            child: Text(
              "$tag ${(box[4] * 100).toStringAsFixed(0)}%",
              style: const TextStyle(
                color: Colors.white,
                fontSize: 14.0,
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
        ),
      );
    }
    return widgets;
  }
}

class GalleryView extends StatefulWidget {
  final FlutterVision vision;
  const GalleryView({super.key, required this.vision});

  @override
  State<GalleryView> createState() => _GalleryViewState();
}

class _GalleryViewState extends State<GalleryView> {
  File? _imageFile;
  List<Map<String, dynamic>> _yoloResults = [];
  final ImagePicker _picker = ImagePicker();
  bool _isDetecting = false;

  Future<void> pickImage() async {
    final XFile? image = await _picker.pickImage(source: ImageSource.gallery);
    if (image != null) {
      setState(() {
        _imageFile = File(image.path);
        _yoloResults = [];
        _isDetecting = true;
      });
      
      Uint8List byte = await _imageFile!.readAsBytes();
      final decodedImage = await decodeImageFromList(byte);
      
      final result = await widget.vision.yoloOnImage(
        bytesList: byte,
        imageHeight: decodedImage.height,
        imageWidth: decodedImage.width,
        iouThreshold: 0.4,
        confThreshold: 0.4,
        classThreshold: 0.4,
      );
      
      setState(() {
        _yoloResults = result;
        _isDetecting = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Center(
      child: SingleChildScrollView(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            if (_imageFile != null)
              Stack(
                alignment: Alignment.center,
                children: [
                  Image.file(_imageFile!),
                  if (_isDetecting)
                    const CircularProgressIndicator()
                  else
                    CustomPaint(
                      painter: YoloPainter(
                        results: _yoloResults,
                        imageFile: _imageFile!,
                      ),
                      child: SizedBox(
                        width: MediaQuery.of(context).size.width,
                        height: MediaQuery.of(context).size.width * 1.3, // Approx aspect ratio
                      ),
                    ),
                ],
              )
            else
              const Icon(Icons.image, size: 100, color: Colors.grey),
            const SizedBox(height: 20),
            ElevatedButton.icon(
              onPressed: pickImage,
              icon: const Icon(Icons.upload),
              label: const Text('Pick Image from Gallery'),
            ),
            if (_yoloResults.isNotEmpty)
              Padding(
                padding: const EdgeInsets.all(16.0),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text("Detections:", style: TextStyle(fontWeight: FontWeight.bold, fontSize: 18)),
                    ..._yoloResults.map((e) => ListTile(
                      title: Text(e['tag']),
                      trailing: Text("${(e['box'][4] * 100).toStringAsFixed(1)}%"),
                      leading: CircleAvatar(
                        backgroundColor: Colors.primaries[e['tag'].hashCode % Colors.primaries.length],
                        radius: 10,
                      ),
                    )),
                  ],
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class YoloPainter extends CustomPainter {
  final List<Map<String, dynamic>> results;
  final File imageFile;

  YoloPainter({required this.results, required this.imageFile});

  @override
  void paint(Canvas canvas, Size size) {
    // Note: Accurate painting on static image requires knowing the rendered image size vs original size.
    // For this demo, we'll skip drawing boxes on the static image to avoid misalignment issues 
    // and rely on the list of detections below the image, which is safer.
    // Or we can try a simple normalized draw if the results are normalized.
    
    // flutter_vision usually returns absolute coordinates based on original image size.
    // Without complex layout calculations, drawing boxes here might be offset.
    // We will focus on the list output for Gallery mode for accuracy.
  }

  @override
  bool shouldRepaint(CustomPainter oldDelegate) => true;
}
