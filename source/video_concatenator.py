#!/usr/bin/env python
# -*- coding: utf-8 -*-
import time
import typing
from typing import Tuple
import cv2

from source.i_frame_post_processor import IFramePostProcessor
from source.utils.ffmpeg_video_reader import FfmpegVideoReader
from source.utils.ffmpeg_video_writer import FfmpegVideoWriter
from source.utils.frozen import Frozen
from source.utils.preview_window import show_preview


class VideoConcatenator(Frozen):
    _KEY_ESC = 27
    _KEY_SPACE = 32

    def __init__(
            self,
            output_video: FfmpegVideoWriter,
            out_frame_width: int,
            out_frame_height,
            show_windows: bool,
    ):
        super().__init__()
        assert isinstance(show_windows, bool)
        assert isinstance(output_video, FfmpegVideoWriter)
        assert isinstance(out_frame_width, int)
        assert isinstance(out_frame_height, int)
        assert output_video.is_opened()
        self._out_video_resolution: Tuple[int, int] = (out_frame_width, out_frame_height)
        self._output_video = output_video
        # показывать кадры в окне и слушать клавиши Esc и пробел
        self._show_windows = show_windows
        self._frame_times: float = 0.0
        self._frame_count: int = 0

        self._post_processors: typing.List[IFramePostProcessor] = []

        # флаг активируется, если пользователь запросил выход
        self._exit_requested = False

        self.freeze()

    def add_post_processor(self, processor: IFramePostProcessor):
        assert isinstance(processor, IFramePostProcessor)
        self._post_processors.append(processor)

    def clear_all_post_processors(self):
        self._post_processors.clear()

    def append_video(self, input_video: FfmpegVideoReader):
        """
        Добавляет в склейку все кадры, которые отдаёт input_video. Какие кадры входного видео
        брать и к какому размеру их приводить, решает тот, кто открыл чтение.
        """
        assert isinstance(input_video, FfmpegVideoReader)
        key = -1
        start_t = time.time()
        frame = input_video.read()
        while frame is not None and key not in [self._KEY_ESC, self._KEY_SPACE]:
            # shape кадра — (высота, ширина, каналы), разрешение — (ширина, высота)
            frame_resolution = frame.shape[1::-1]
            assert frame_resolution == self._out_video_resolution, (
                f'размер кадра {frame_resolution} не совпадает с выходным {self._out_video_resolution}')
            if self._show_windows:
                show_preview('frame', frame)

            self._output_video.write(frame)

            for post_processor in self._post_processors:
                post_processor.process_frame(frame)

            if self._show_windows:
                # без окна клавиши не приходят, а waitKey только тратит время
                key = cv2.waitKey(1)
            end_t = time.time()
            frame_time = end_t - start_t
            self._frame_times += frame_time
            self._frame_count += 1

            start_t = time.time()
            frame = input_video.read()
        if key == self._KEY_ESC:
            self._exit_requested = True

    def get_avg_frame_time(self) -> float:
        # из битого файла может не прочитаться ни одного кадра
        return self._frame_times / self._frame_count if self._frame_count > 0 else 0.0

    def reset_avg_frame_time(self):
        self._frame_times = 0.0
        self._frame_count = 0

    def is_exit_requested(self):
        return self._exit_requested
