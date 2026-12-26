from pathlib import Path

from setuptools import find_packages, setup

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # старые setuptools
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class bdist_wheel(_bdist_wheel):
    """Колесо содержит нативную библиотеку, поэтому помечаем его как платформенное, а не 'any'."""

    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        # Библиотека грузится через ctypes, поэтому не зависит от версии CPython
        _, _, plat = super().get_tag()
        return "py3", "none", plat


here = Path(__file__).parent
long_description = (here / "README.md").read_text(encoding="utf-8")

setup(
    name="pyai-new",
    version="1.0.0",
    author="Gleb284644pyai",
    description="Нейросетевой движок на C++ с Python-интерфейсом (CPU, GPU)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    license="MIT",
    packages=find_packages(include=["pyai_new", "pyai_new.*"]),
    package_data={"pyai_new": ["*.dll", "*.so", "*.cpp"]},
    include_package_data=True,
    install_requires=["matplotlib"],
    cmdclass={"bdist_wheel": bdist_wheel},
    python_requires=">=3.8",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.12",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Development Status :: 4 - Beta",
    ],
)
