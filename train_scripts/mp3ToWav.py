from pydub import AudioSegment
import os

input_folder = "songs_mp3"
output_folder = "songs"
os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.mp3', '.flac', '.m4a', '.ogg', '.aac')):
        filepath = os.path.join(input_folder, filename)
        song = AudioSegment.from_file(filepath)
        wav_name = os.path.splitext(filename)[0] + ".wav"
        wav_path = os.path.join(output_folder, wav_name)
        song.export(wav_path, format="wav")
        print("Converted:", filename, "→", wav_name)
