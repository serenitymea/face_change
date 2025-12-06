from pipeline.pipeline import ImprovedDeepfakePipeline

if __name__ == "__main__":
    pipeline = ImprovedDeepfakePipeline(device="cpu")

    input_video = "input/IMG_0644.mp4"
    output_video = "output/output.mp4"
    target_face = "input/target_face.jpg"

    pipeline.process_video(
        input_path=input_video,
        output_path=output_video,
        target_face_path=target_face
    )
