import Foundation
import Vision
import ImageIO

// Read text locally using Apple Vision. Supports both legacy directory mode
// (`ocr DIRECTORY [options]`) and persistent JSON-lines daemon mode
// (`ocr --daemon [options]`) with native CGImageSource thumbnail decode.
let rawArgs = Array(CommandLine.arguments.dropFirst())
guard !rawArgs.isEmpty else {
    fatalError("usage: ocr DIRECTORY [options] | ocr --daemon [options]")
}

let daemonMode = rawArgs.first == "--daemon"
let directory: URL? = daemonMode ? nil : URL(fileURLWithPath: rawArgs[0]).standardizedFileURL
let arguments = Array(rawArgs.dropFirst())
let tiled = arguments.contains("--tiles")
let languageCorrection = arguments.contains("--language-correction")
var candidateCount = 1
var maxEdge = 2400
var customWords = [String]()
var optionIndex = 0
while optionIndex < arguments.count {
    switch arguments[optionIndex] {
    case "--tiles", "--language-correction":
        optionIndex += 1
    case "--max-edge":
        guard optionIndex + 1 < arguments.count,
              let value = Int(arguments[optionIndex + 1]), (256...8192).contains(value) else {
            fatalError("--max-edge must be an integer from 256 to 8192")
        }
        maxEdge = value
        optionIndex += 2
    case "--candidate-count":
        guard optionIndex + 1 < arguments.count,
              let value = Int(arguments[optionIndex + 1]), (1...10).contains(value) else {
            fatalError("--candidate-count must be an integer from 1 to 10")
        }
        candidateCount = value
        optionIndex += 2
    case "--custom-word":
        guard optionIndex + 1 < arguments.count,
              !arguments[optionIndex + 1].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            fatalError("--custom-word requires a non-empty string")
        }
        customWords.append(arguments[optionIndex + 1])
        optionIndex += 2
    default:
        fatalError("unknown OCR option: \(arguments[optionIndex])")
    }
}
guard languageCorrection || customWords.isEmpty else {
    fatalError("--custom-word requires --language-correction")
}

func makeTextRequest() -> VNRecognizeTextRequest {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = languageCorrection
    request.recognitionLanguages = ["en-US"]
    if languageCorrection {
        request.customWords = customWords
    }
    return request
}

func recognize(image: CGImage, orientation: CGImagePropertyOrientation, request: VNRecognizeTextRequest) throws -> [[String: Any]] {
    var rows = [[String: Any]]()
    var regions = [CGRect(x: 0, y: 0, width: image.width, height: image.height)]
    if tiled {
        let w = Double(image.width), h = Double(image.height)
        for y in [0.0, 0.4] {
            for x in [0.0, 0.4] {
                regions.append(CGRect(x: x * w, y: y * h, width: 0.6 * w, height: 0.6 * h))
            }
        }
    }
    for (index, region) in regions.enumerated() {
        let crop = (regions.count == 1) ? image : (image.cropping(to: region) ?? image)
        try VNImageRequestHandler(cgImage: crop, orientation: orientation).perform([request])
        for observation in request.results ?? [] {
            let recognized = observation.topCandidates(candidateCount)
            guard let candidate = recognized.first else { continue }
            let box = observation.boundingBox
            var row: [String: Any] = [
                "text": candidate.string,
                "confidence": candidate.confidence,
                "region_index": index,
                "box_in_region": [box.minX, box.minY, box.width, box.height],
            ]
            if candidateCount > 1 {
                row["candidates"] = recognized.enumerated().map { rank, item in
                    ["rank": rank, "text": item.string, "confidence": item.confidence] as [String: Any]
                }
            }
            rows.append(row)
        }
    }
    return rows
}

func emitJSON(_ obj: [String: Any]) {
    let data = try! JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
    print(String(data: data, encoding: .utf8)!)
    fflush(stdout)
}

if daemonMode {
    emitJSON(["daemon_ready": true])
    let rotationSpecs: [(Int, CGImagePropertyOrientation)] = [
        (0, .up),
        (90, .right),
        (180, .down),
        (270, .left),
    ]
    let osVersion = ProcessInfo.processInfo.operatingSystemVersionString
    while let line = readLine() {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { continue }
        autoreleasepool {
            let start = Date()
            var filePath = ""
            do {
                guard let reqData = trimmed.data(using: .utf8),
                      let reqObj = try JSONSerialization.jsonObject(with: reqData) as? [String: Any],
                      let path = reqObj["file"] as? String else {
                    throw NSError(domain: "SurgeOCR", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid daemon request JSON"])
                }
                filePath = path
                let reqMaxEdge = (reqObj["max_edge"] as? Int) ?? maxEdge
                let url = URL(fileURLWithPath: path).standardizedFileURL
                guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
                    throw NSError(domain: "SurgeOCR", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot open image source"])
                }
                let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
                let rawW = (props?[kCGImagePropertyPixelWidth] as? Int) ?? 0
                let rawH = (props?[kCGImagePropertyPixelHeight] as? Int) ?? 0
                let orientRaw = (props?[kCGImagePropertyOrientation] as? UInt32) ?? 1
                let swapsAxes = (5...8).contains(orientRaw)
                let origW = swapsAxes ? rawH : rawW
                let origH = swapsAxes ? rawW : rawH

                // Decode & downscale directly with EXIF transform applied (never upscales)
                let longEdge = max(origW, origH)
                let thumbOpts: [CFString: Any] = [
                    kCGImageSourceCreateThumbnailFromImageAlways: true,
                    kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceShouldCacheImmediately: true,
                    kCGImageSourceThumbnailMaxPixelSize: (longEdge > 0 ? min(reqMaxEdge, longEdge) : reqMaxEdge),
                ]
                guard let thumb = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbOpts as CFDictionary) else {
                    throw NSError(domain: "SurgeOCR", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot decode thumbnail"])
                }
                let tw = thumb.width
                let th = thumb.height
                let effOrigW = origW > 0 ? origW : tw
                let effOrigH = origH > 0 ? origH : th

                let request = makeTextRequest()
                var rotations = [[String: Any]]()
                for (angle, orient) in rotationSpecs {
                    let rotStart = Date()
                    let rows = try recognize(image: thumb, orientation: orient, request: request)
                    let rSize = (angle == 90 || angle == 270) ? [th, tw] : [tw, th]
                    var entry: [String: Any] = [
                        "rotation_clockwise": angle,
                        "size": rSize,
                        "seconds": Date().timeIntervalSince(rotStart),
                        "text": rows,
                    ]
                    if languageCorrection {
                        entry["vision_request_revision"] = request.revision
                        entry["operating_system"] = osVersion
                    }
                    rotations.append(entry)
                }
                emitJSON([
                    "file": url.path,
                    "original_exif_oriented_size": [effOrigW, effOrigH],
                    "rotations": rotations,
                    "seconds": Date().timeIntervalSince(start),
                ])
            } catch {
                emitJSON(["file": filePath, "error": String(describing: error)])
            }
        }
    }
    exit(0)
}

// Legacy directory mode
let files = FileManager.default.enumerator(at: directory!, includingPropertiesForKeys: nil)!
let extensions = Set(["jpg", "jpeg", "png", "heic", "webp"])
for case let url as URL in files {
    guard extensions.contains(url.pathExtension.lowercased()) else { continue }
    let start = Date()
    do {
        let request = makeTextRequest()
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw NSError(domain: "SurgeOCR", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot decode image"])
        }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let orientation = CGImagePropertyOrientation(rawValue: (properties?[kCGImagePropertyOrientation] as? UInt32) ?? 1) ?? .up
        let rows = try recognize(image: image, orientation: orientation, request: request)
        var result: [String: Any] = ["file": url.path, "seconds": Date().timeIntervalSince(start), "text": rows]
        if languageCorrection {
            result["vision_request_revision"] = request.revision
            result["operating_system"] = ProcessInfo.processInfo.operatingSystemVersionString
        }
        emitJSON(result)
    } catch {
        emitJSON(["file": url.path, "error": String(describing: error)])
    }
}
